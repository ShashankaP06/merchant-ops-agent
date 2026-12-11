"""Run the golden set and print a scorecard.

    python -m merchant_ops.evals                     # all cases, offline
    python -m merchant_ops.evals --case triage-7d    # one case (repeatable)
    python -m merchant_ops.evals --json              # print the JSON report instead

Every run seeds its own throwaway merchant DB with a fixed clock (`FIXED_NOW`),
so the right answers never move: CI seeds `data/merchant.db` with today's
date, which would shift every time window.

Exit code: 0 if every case passed, 1 if any case failed a check, 2 if any
case could not run at all (a harness or script bug, not a wrong answer).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable

from merchant_ops.agent import ChatClient, run_agent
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
    """Run one case and return everything the scorers may look at."""
    tap = Tap(client)
    inp = case["input"]
    if case["kind"] == "triage":
        output = triage_failed_payments(tap, since_days=inp.get("since_days", 30),
                                        limit=inp.get("limit", 10), db_path=db_path, now=now)
        answer = output["summary"]
    else:
        output = run_agent(inp["question"], tap, max_steps=inp.get("max_steps", 8),
                           db_path=db_path, now=now)
        answer = output["answer"]
    return {"kind": case["kind"], "output": output, "answer": answer,
            "tool_calls": tool_calls_from(tap.last_messages),
            "model_saw": [m.get("content") for m in tap.last_messages if m.get("role") == "tool"]}


def scripted_client(case: dict) -> ChatClient:
    return ScriptedModel(case["model"])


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
            "scores": scores, "answer": obs["answer"]}


def run_all(cases: list[dict], *, client_for: Callable[[dict], ChatClient] = scripted_client,
            db_path=None, now: datetime = FIXED_NOW, mode: str = "scripted") -> dict:
    """Run every case and build the JSON report. Deterministic, so two reports diff cleanly."""
    with tempfile.TemporaryDirectory() as tmp:
        db = db_path or seed(Path(tmp) / "merchant.db", now=now)
        results = [run_case(c, client_for(c), db_path=db, now=now) for c in cases]

    by_scorer: dict[str, dict] = {}
    for r in results:
        for s in r["scores"]:
            row = by_scorer.setdefault(s["name"], {"passed": 0, "total": 0})
            row["total"] += 1
            row["passed"] += s["passed"]
    counts = Counter(r["result"] for r in results)
    return {"mode": mode, "now": now.isoformat(),
            "summary": {"cases": len(results), "passed": counts["pass"],
                        "failed": counts["fail"], "errors": counts["error"],
                        "by_scorer": {s.__name__: by_scorer[s.__name__]
                                      for s in SCORERS if s.__name__ in by_scorer}},
            "cases": results}


def render(report: dict) -> str:
    """The human-readable scorecard."""
    s = report["summary"]
    lines = [f"Golden set: {s['cases']} cases ({report['mode']}, now={report['now']})", ""]
    width = max([len(r["id"]) for r in report["cases"]] + [4])
    for r in report["cases"]:
        mark = {"pass": "PASS", "fail": "FAIL", "error": "ERROR"}[r["result"]]
        lines.append(f"  {mark:5}  {r['id']:{width}}  "
                     f"{sum(x['passed'] for x in r['scores'])}/{len(r['scores'])} checks")
        for x in r["scores"]:
            if not x["passed"]:
                lines.append(f"         {'':{width}}  - {x['name']}: {x['detail']}")
        if r["result"] == "error":
            lines.append(f"         {'':{width}}  - {r['error']}")
    lines += ["", "By scorer:"]
    for name, row in s["by_scorer"].items():
        pct = 100 * row["passed"] / row["total"]
        lines.append(f"  {name:18} {row['passed']:3}/{row['total']:<3} {pct:5.1f}%")
    lines += ["", f"{s['passed']} passed, {s['failed']} failed, {s['errors']} errors"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m merchant_ops.evals",
                                     description="Score the agent against the golden set.")
    parser.add_argument("--golden", default=str(GOLDEN), help="golden-set JSONL file")
    parser.add_argument("--out", default=str(REPORT), help="where to write the JSON report")
    parser.add_argument("--case", action="append", default=[], metavar="ID",
                        help="run only this case (repeatable)")
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    parser.add_argument("--verbose", action="store_true",
                        help="show the agent's own log output (scripted outages log errors)")
    args = parser.parse_args(argv)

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

    report = run_all(cases)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else render(report))
    if not args.json:
        print(f"Report: {out}")
    s = report["summary"]
    return 2 if s["errors"] else 1 if s["failed"] else 0
