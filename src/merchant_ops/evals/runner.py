"""Run the golden set and print a scorecard.

    python -m merchant_ops.evals                     # scripted model, offline (default)
    python -m merchant_ops.evals --replay            # recorded real-model answers, offline
    python -m merchant_ops.evals --record            # real providers, saves cassettes (needs keys)
    python -m merchant_ops.evals --live              # real providers, saves nothing (needs keys)
    python -m merchant_ops.evals --case triage-7d    # one case (repeatable)
    python -m merchant_ops.evals --json              # print the JSON report instead
    python -m merchant_ops.evals --check             # CI gate: thresholds + baseline diff (gate.py)

Modes: a case runs in every mode unless it lists `"modes"`. Cases whose point
is a scripted mistake or outage (an invented ID, prose instead of JSON, a
provider failing) list `["scripted"]`: a real model can't be told to fail.

Every run seeds its own throwaway merchant DB with a fixed clock (`FIXED_NOW`),
so the right answers never move: CI seeds `data/merchant.db` with today's
date, which would shift every time window.

Each case also reports `metrics` from its trace (tracing.py): latency, model
calls, tool calls and tokens (tokens are 0 for the scripted model, which
reports no usage). Latency is the one field that changes between identical
runs; compare reports with `stable(report)` to ignore it.

Exit code: 0 if every case passed, 1 if any case failed a check, 2 if any
case could not run at all (a harness or script bug, not a wrong answer).
With --check the limits in evals/thresholds.json decide instead: 0 the gate
holds, 1 a limit is broken (including a crashed case or stale cassette),
2 the golden set or thresholds file is broken.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable

from merchant_ops import tracing
from merchant_ops.agent import ChatClient, run_agent
from merchant_ops.evals import cassettes, gate
from merchant_ops.evals.scorers import SCORERS, Scorer, score
from merchant_ops.evals.scripted import ScriptedModel
from merchant_ops.seed_db import seed
from merchant_ops.triage import triage_failed_payments

REPO = Path(__file__).resolve().parents[3]
GOLDEN = REPO / "evals" / "golden.jsonl"
REPORT = REPO / "data" / "evals" / "report.json"

# The clock every golden answer was worked out against (same as tests/test_triage.py).
FIXED_NOW = datetime(2026, 12, 1, 12, 0, 0)
KINDS = ("triage", "ask")
MODES = ("scripted", "replay", "record", "live")


class GoldenSetError(ValueError):
    """The golden-set file itself is broken (bad JSON, duplicate id, unknown kind)."""


def load_cases(path: str | Path = GOLDEN) -> list[dict]:
    """One case per non-blank line. Fails loudly: a silently skipped case is a lost test."""
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except ValueError as exc:
            raise GoldenSetError(f"{path}:{n}: not valid JSON ({exc})") from exc
        for key in ("id", "kind", "input", "model", "expect"):
            if key not in case:
                raise GoldenSetError(f"{path}:{n}: case has no {key!r}")
        if case["kind"] not in KINDS:
            raise GoldenSetError(f"{path}:{n}: kind must be one of {KINDS}, not {case['kind']!r}")
        bad_modes = set(case.get("modes", MODES)) - set(MODES)
        if bad_modes:
            raise GoldenSetError(f"{path}:{n}: unknown mode(s) {sorted(bad_modes)}")
        if case["id"] in seen:
            raise GoldenSetError(f"{path}:{n}: duplicate case id {case['id']!r}")
        seen.add(case["id"])
        cases.append(case)
    return cases


class Tap:
    """Wraps any ChatClient and keeps the last request, so we can see exactly
    which tools were called and what the model was shown. Works the same for
    scripted, replayed (#19) and live clients."""

    def __init__(self, inner: ChatClient):
        self.inner = inner
        self.last_messages: list[dict] = []

    def chat(self, messages, tools=None):
        self.last_messages = copy.deepcopy(messages)
        return self.inner.chat(messages, tools=tools)


def tool_calls_from(messages: list[dict]) -> list[dict]:
    """[{"name", "arguments", "result"}] in call order, from an OpenAI-style message list."""
    results = {m.get("tool_call_id"): m.get("content")
               for m in messages if m.get("role") == "tool"}
    calls = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            calls.append({"name": fn.get("name"), "arguments": fn.get("arguments"),
                          "result": results.get(tc.get("id"))})
    return calls


def observe(case: dict, client: ChatClient, *, db_path, now: datetime) -> dict:
    """Run one case and return everything the scorers may look at, plus its metrics."""
    tap = Tap(client)
    tracer = tracing.MemoryTracer()
    inp = case["input"]
    if case["kind"] == "triage":
        output = triage_failed_payments(tap, since_days=inp.get("since_days", 30),
                                        limit=inp.get("limit", 10), db_path=db_path, now=now,
                                        tracer=tracer)
        answer = output["summary"]
    else:
        output = run_agent(inp["question"], tap, max_steps=inp.get("max_steps", 8),
                           db_path=db_path, now=now, tracer=tracer)
        answer = output["answer"]
    return {"kind": case["kind"], "output": output, "answer": answer,
            "tool_calls": tool_calls_from(tap.last_messages),
            "model_saw": [m.get("content") for m in tap.last_messages if m.get("role") == "tool"],
            "metrics": metrics(tracer.records[-1] if tracer.records else None)}


METRICS = ("latency_ms", "model_calls", "tool_calls", "input_tokens", "output_tokens")


def metrics(trace: dict | None) -> dict:
    """Latency, model calls, tool calls and tokens for one case, from its trace."""
    if trace is None:  # tracing failed: the case still counts, its metrics are zero
        return dict.fromkeys(METRICS, 0)
    return {"latency_ms": round(trace["duration_ms"] or 0, 1), **trace["totals"]}


def stable(report: dict) -> dict:
    """The report without latency, the only field that differs between identical runs."""
    out = copy.deepcopy(report)
    out["summary"].get("metrics", {}).pop("latency_ms", None)
    for case in out["cases"]:
        case.get("metrics", {}).pop("latency_ms", None)
    return out


def runs_in(case: dict, mode: str) -> bool:
    return mode in case.get("modes", MODES)


def scripted_client(case: dict) -> ChatClient:
    return ScriptedModel(case["model"])


def replay_client(directory=cassettes.CASSETTES):
    def make(case: dict) -> ChatClient:
        try:
            return cassettes.ReplayClient.load(case["id"], directory)
        except cassettes.CassetteError as exc:
            return _Broken(exc)  # reported as this case's error, the rest still run
    return make


def real_client(provider: str | None = None) -> ChatClient:
    """The production LLMClient, optionally limited to one provider (e.g. "groq")."""
    from merchant_ops.providers import LLMClient, default_providers
    providers = default_providers()
    if provider:
        providers = [p for p in providers if p.name == provider]
        if not providers:
            raise ValueError(f"unknown provider {provider!r}")
    return LLMClient(providers=providers)


def configured_providers(provider: str | None = None) -> list[str]:
    """Names of the real providers that can be called (have a key, or need none)."""
    from merchant_ops.providers import default_providers
    return [p.name for p in default_providers()
            if p.available and (provider is None or p.name == provider)]


class _Broken:
    """A client that fails on first use, so a bad cassette is one case's error."""

    def __init__(self, exc: Exception):
        self.exc = exc

    def chat(self, messages, tools=None):
        raise self.exc


def run_case(case: dict, client: ChatClient, *, db_path, now: datetime,
             scorers: list[Scorer] = SCORERS) -> dict:
    """One case's report entry. A crash is an `error`, never a low score."""
    try:
        obs = observe(case, client, db_path=db_path, now=now)
    except Exception as exc:  # the harness or the script broke, not the agent's answer
        return {"id": case["id"], "kind": case["kind"], "result": "error",
                "error": f"{type(exc).__name__}: {exc}", "scores": []}
    scores = score(obs, case, scorers)
    return {"id": case["id"], "kind": case["kind"],
            "result": "pass" if all(s["passed"] for s in scores) else "fail",
            "scores": scores, "answer": obs["answer"], "metrics": obs["metrics"]}


def run_all(cases: list[dict], *, client_for: Callable[[dict], ChatClient] = scripted_client,
            db_path=None, now: datetime = FIXED_NOW, mode: str = "scripted",
            after: Callable[[dict, ChatClient, dict], None] | None = None,
            pause_s: float = 0.0) -> dict:
    """Run every case that runs in `mode` and build the JSON report.

    Deterministic for scripted and replay, so two reports diff cleanly.
    `after(case, client, result)` runs after each case (recording uses it to
    save the cassette); `pause_s` spaces out live calls for free-tier rate limits.
    """
    skipped = [c["id"] for c in cases if not runs_in(c, mode)]
    cases = [c for c in cases if runs_in(c, mode)]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        db = db_path or seed(Path(tmp) / "merchant.db", now=now)
        for i, c in enumerate(cases):
            if i and pause_s:
                time.sleep(pause_s)
            client = client_for(c)
            result = run_case(c, client, db_path=db, now=now)
            if after:
                after(c, client, result)
            results.append(result)

    by_scorer: dict[str, dict] = {}
    for r in results:
        for s in r["scores"]:
            row = by_scorer.setdefault(s["name"], {"passed": 0, "total": 0})
            row["total"] += 1
            row["passed"] += s["passed"]
    counts = Counter(r["result"] for r in results)
    totals = {k: sum(r.get("metrics", {}).get(k, 0) for r in results) for k in METRICS}
    totals["latency_ms"] = round(totals["latency_ms"], 1)
    return {"mode": mode, "now": now.isoformat(),
            "summary": {"cases": len(results), "passed": counts["pass"],
                        "failed": counts["fail"], "errors": counts["error"],
                        "skipped": skipped, "metrics": totals,
                        "by_scorer": {s.__name__: by_scorer[s.__name__]
                                      for s in SCORERS if s.__name__ in by_scorer}},
            "cases": results}


def render(report: dict) -> str:
    """The human-readable scorecard."""
    s = report["summary"]
    lines = [f"Golden set: {s['cases']} cases ({report['mode']}, now={report['now']})"]
    if s["skipped"]:
        lines.append(f"Skipped {len(s['skipped'])} scripted-only cases: {', '.join(s['skipped'])}")
    lines.append("")
    width = max([len(r["id"]) for r in report["cases"]] + [4])
    for r in report["cases"]:
        mark = {"pass": "PASS", "fail": "FAIL", "error": "ERROR"}[r["result"]]
        m = r.get("metrics")
        cost = (f"  {m['latency_ms']:7.1f} ms  {m['model_calls']} model / {m['tool_calls']} tool "
                f"calls  tokens {m['input_tokens']}/{m['output_tokens']}") if m else ""
        lines.append(f"  {mark:5}  {r['id']:{width}}  "
                     f"{sum(x['passed'] for x in r['scores'])}/{len(r['scores'])} checks{cost}")
        for x in r["scores"]:
            if not x["passed"]:
                lines.append(f"         {'':{width}}  - {x['name']}: {x['detail']}")
        if r["result"] == "error":
            lines.append(f"         {'':{width}}  - {r['error']}")
    lines += ["", "By scorer:"]
    for name, row in s["by_scorer"].items():
        pct = 100 * row["passed"] / row["total"]
        lines.append(f"  {name:18} {row['passed']:3}/{row['total']:<3} {pct:5.1f}%")
    if s.get("metrics"):
        m = s["metrics"]
        lines += ["", f"Cost: {m['model_calls']} model calls, {m['tool_calls']} tool calls, "
                      f"tokens in/out {m['input_tokens']}/{m['output_tokens']}, "
                      f"{m['latency_ms']:.0f} ms in total"]
    lines += ["", f"{s['passed']} passed, {s['failed']} failed, {s['errors']} errors"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m merchant_ops.evals",
                                     description="Score the agent against the golden set.")
    parser.add_argument("--golden", default=str(GOLDEN), help="golden-set JSONL file")
    parser.add_argument("--out", default=str(REPORT), help="where to write the JSON report")
    parser.add_argument("--case", action="append", default=[], metavar="ID",
                        help="run only this case (repeatable)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", dest="mode", action="store_const", const="replay",
                      help="answer from recorded cassettes (offline)")
    mode.add_argument("--record", dest="mode", action="store_const", const="record",
                      help="call real providers and save cassettes (needs keys in .env)")
    mode.add_argument("--live", dest="mode", action="store_const", const="live",
                      help="call real providers, save nothing (needs keys in .env)")
    parser.set_defaults(mode="scripted")
    parser.add_argument("--cassettes", default=str(cassettes.CASSETTES),
                        help="cassette directory (replay/record)")
    parser.add_argument("--provider", choices=["groq", "gemini", "ollama"],
                        help="record/live: use only this provider, so one cassette set "
                             "comes from one model")
    parser.add_argument("--pause", type=float, default=0.0, metavar="SECONDS",
                        help="record/live: wait between cases (free-tier rate limits)")
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    parser.add_argument("--verbose", action="store_true",
                        help="show the agent's own log output (scripted outages log errors)")
    gating = parser.add_argument_group("CI gate")
    gating.add_argument("--check", action="store_true",
                        help="exit 1 if a limit in the thresholds file is broken, and diff "
                             "against the baseline")
    gating.add_argument("--thresholds", default=str(gate.THRESHOLDS), help="thresholds file")
    gating.add_argument("--baseline", metavar="FILE",
                        help="baseline report (default: evals/baselines/<mode>.json)")
    gating.add_argument("--update-baseline", action="store_true",
                        help="implies --check; if the gate passes, save this run as the new "
                             "baseline (commit it to raise the bar)")
    gating.add_argument("--summary", metavar="FILE",
                        help="append a Markdown scorecard to FILE (CI: $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)
    args.check = args.check or args.update_baseline

    if not args.verbose:
        # Outage cases make the agent log tracebacks on purpose; they'd bury the scorecard.
        logging.getLogger("merchant_ops").setLevel(logging.CRITICAL)

    try:
        cases = load_cases(args.golden)
    except (OSError, GoldenSetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.case:
        unknown = sorted(set(args.case) - {c["id"] for c in cases})
        if unknown:
            print(f"error: no case with id {', '.join(unknown)}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c["id"] in args.case]
    if args.update_baseline and args.case:
        print("error: --update-baseline needs the whole golden set, not --case", file=sys.stderr)
        return 2
    thresholds = None
    if args.check:
        try:
            thresholds = gate.load_thresholds(args.thresholds)
        except gate.ThresholdsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.mode in ("record", "live"):
        if not configured_providers(args.provider):
            print("error: no LLM provider is configured. Add GROQ_API_KEY or GEMINI_API_KEY "
                  "to .env (see .env.example).", file=sys.stderr)
            return 2

    saved: list[str] = []

    def save_cassette(case, client, result):
        # A case whose provider failed has no complete recording: keep the old one.
        if client.failure:
            result.update(result="error", error=f"not saved: {client.failure} (the provider "
                                                "failed; the previous cassette is kept)")
        elif result["result"] != "error":
            try:
                cassettes.save(client.cassette(), args.cassettes)
                saved.append(case["id"])
            except cassettes.UnsafeCassette as exc:
                result.update(result="error", error=f"not saved: {exc}")

    if args.mode == "replay":
        client_for = replay_client(args.cassettes)
    elif args.mode in ("record", "live"):
        def client_for(case):
            client = real_client(args.provider)
            return cassettes.RecordingClient(client, case["id"]) if args.mode == "record" else client
    else:
        client_for = scripted_client
    report = run_all(cases, client_for=client_for, mode=args.mode,
                     after=save_cassette if args.mode == "record" else None,
                     pause_s=args.pause if args.mode in ("record", "live") else 0.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else render(report))
    if not args.json:
        print(f"Report: {out}")
        if args.mode == "record":
            print(f"Saved {len(saved)} cassette(s) to {args.cassettes}")
    if args.check:
        return run_gate(report, thresholds, args)
    s = report["summary"]
    return 2 if s["errors"] else 1 if s["failed"] else 0


def run_gate(report: dict, thresholds: dict, args) -> int:
    """Apply the thresholds, diff against the baseline, write the summary. 0 holds, 1 broken."""
    problems = gate.check(report, thresholds)
    path = Path(args.baseline) if args.baseline else gate.baseline_path(report["mode"])
    baseline = gate.load_baseline(path)
    d = gate.diff(stable(report), stable(baseline)) if baseline else None
    shown = _display(path)
    print(gate.render_text(report, thresholds, problems, d, shown),
          file=sys.stderr if args.json else sys.stdout)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(gate.render_markdown(report, thresholds, problems, d, shown))
    if args.update_baseline:
        if problems:
            print(f"Baseline not updated: the gate failed. {shown} is unchanged.", file=sys.stderr)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stable(report), indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
            print(f"Baseline updated: {shown}. Commit it to make this the new bar.")
    return 1 if problems else 0


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)
