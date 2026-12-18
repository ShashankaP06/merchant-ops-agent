"""The CI eval gate: is this report good enough to merge, and what changed?

    python -m merchant_ops.evals --check                     # gate + diff against the baseline
    python -m merchant_ops.evals --check --summary FILE      # also write a Markdown scorecard
    python -m merchant_ops.evals --check --update-baseline   # raise the bar on purpose

Two kinds of limits, both in `evals/thresholds.json`:

- **Hard rules** (`no_invented_ids`, `privacy`) must pass on every case that
  checks them. One invented order ID or one leaked phone number fails the gate,
  however good the rest is: some mistakes are never acceptable at any rate.
- **Minimum rates** for quality scorers (recovery accuracy, tool use, ...). A
  real model wobbles a little, so these allow some slack; a gate that fails at
  random gets ignored, then deleted. A mode can tighten them (the scripted
  model is deterministic, so it must stay at 100%).

Plus `max_errors`: a case that crashed or hit a stale cassette proves nothing,
so it can't quietly count as "not failed".

The **baseline** (`evals/baselines/<mode>.json`) is the last good report,
committed. `diff()` lists which cases got better or worse against it. It
ignores latency (`runner.stable`), the one field that changes between
identical runs. The diff explains a failure; the thresholds decide it.
"""

from __future__ import annotations

import json
from pathlib import Path

from merchant_ops.evals.scorers import SCORERS

REPO = Path(__file__).resolve().parents[3]
THRESHOLDS = REPO / "evals" / "thresholds.json"
BASELINES = REPO / "evals" / "baselines"
SCORER_NAMES = [s.__name__ for s in SCORERS]
COUNTED = ("model_calls", "tool_calls", "input_tokens", "output_tokens")  # no latency


class ThresholdsError(ValueError):
    """thresholds.json itself is broken (unknown scorer, rate outside 0..1)."""


def load_thresholds(path: str | Path = THRESHOLDS) -> dict:
    try:
        t = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ThresholdsError(f"can't read {path}: {exc}") from exc
    validate(t, str(path))
    return t


def validate(t: dict, where: str = "thresholds") -> None:
    hard = t.get("hard_rules", [])
    rate_sets = [("min_rates", t.get("min_rates", {}))]
    rate_sets += [(f"modes.{m}.min_rates", o.get("min_rates", {}))
                  for m, o in t.get("modes", {}).items()]
    unknown = sorted(set(hard).union(*(r for _, r in rate_sets)) - set(SCORER_NAMES))
    if unknown:
        raise ThresholdsError(f"{where}: unknown scorer(s) {unknown}; known: {SCORER_NAMES}")
    for label, rates in rate_sets:
        both = sorted(set(rates) & set(hard))
        if both:
            raise ThresholdsError(f"{where}: {both} in {label} are hard rules already (always 100%)")
        bad = {k: v for k, v in rates.items()
               if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 1}
        if bad:
            raise ThresholdsError(f"{where}: {label} must be between 0 and 1, got {bad}")
    if not isinstance(t.get("max_errors", 0), int) or t.get("max_errors", 0) < 0:
        raise ThresholdsError(f"{where}: max_errors must be a whole number >= 0")


def rates_for(t: dict, mode: str) -> dict[str, float]:
    return {**t.get("min_rates", {}), **t.get("modes", {}).get(mode, {}).get("min_rates", {})}


def rows(report: dict, t: dict) -> list[dict]:
    """One row per gated scorer: what it scored, what it needs, and whether it held."""
    by = report["summary"]["by_scorer"]
    needs = {**{n: 1.0 for n in t.get("hard_rules", [])}, **rates_for(t, report["mode"])}
    out = []
    for name in SCORER_NAMES:
        if name not in needs:
            continue
        passed, total = by.get(name, {}).get("passed", 0), by.get(name, {}).get("total", 0)
        rate = passed / total if total else None
        out.append({"scorer": name, "kind": "hard" if name in t.get("hard_rules", []) else "rate",
                    "passed": passed, "total": total, "rate": rate, "need": needs[name],
                    # A rule that checked nothing proves nothing: count it as broken.
                    "ok": rate is not None and rate >= needs[name] - 1e-9})
    return out


def check(report: dict, t: dict) -> list[str]:
    """Every broken limit, in plain words. Empty means the gate passes."""
    problems = []
    for r in rows(report, t):
        if r["ok"]:
            continue
        if r["total"] == 0:
            problems.append(f"{r['scorer']}: no case checked it, so it can't be trusted")
            continue
        failing = [c["id"] for c in report["cases"]
                   if any(s["name"] == r["scorer"] and not s["passed"] for s in c["scores"])]
        if r["kind"] == "hard":
            problems.append(f"hard rule {r['scorer']} broken in {', '.join(failing)} "
                            f"(must pass every case)")
        else:
            problems.append(f"{r['scorer']} passed {r['passed']}/{r['total']} "
                            f"({r['rate']:.0%}), below the minimum {r['need']:.0%}; "
                            f"failing: {', '.join(failing)}")
    errors = [c for c in report["cases"] if c["result"] == "error"]
    if len(errors) > t.get("max_errors", 0):
        for c in errors:
            if c.get("error", "").startswith("StaleCassette"):
                problems.append(f"{c['id']}: stale cassette, the agent now asks the model something "
                                f"else. Re-record: python -m merchant_ops.evals --record "
                                f"--case {c['id']} ({c['error']})")
            else:
                problems.append(f"{c['id']}: could not run ({c.get('error')})")
    return problems


# ---- baseline ----

def baseline_path(mode: str, directory: str | Path = BASELINES) -> Path:
    return Path(directory) / f"{mode}.json"


def load_baseline(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _case_view(case: dict) -> dict:
    failed = sorted(s["name"] for s in case.get("scores", []) if not s["passed"])
    return {"result": case["result"], "failed": failed,
            "checks": (sum(s["passed"] for s in case.get("scores", [])), len(case.get("scores", []))),
            "metrics": {k: case.get("metrics", {}).get(k) for k in COUNTED}}


RANK = {"error": 0, "fail": 1, "pass": 2}


def diff(report: dict, baseline: dict) -> dict:
    """Per-case changes against the baseline. Latency is never compared.

    Returns {"worse", "better", "changed", "new", "removed"}: lists of
    {"id", "was", "now", "detail"} (new/removed are plain ids).
    `changed` is same result, different detail (other checks failing, more
    model calls, more tokens): worth a look, not a regression by itself.
    """
    old = {c["id"]: _case_view(c) for c in baseline.get("cases", [])}
    new = {c["id"]: _case_view(c) for c in report.get("cases", [])}
    out = {"worse": [], "better": [], "changed": [],
           "new": sorted(set(new) - set(old)), "removed": sorted(set(old) - set(new))}
    for cid in [c["id"] for c in report.get("cases", [])]:
        if cid not in old or old[cid] == new[cid]:
            continue
        a, b = old[cid], new[cid]
        detail = []
        if a["failed"] != b["failed"]:
            gone, came = sorted(set(a["failed"]) - set(b["failed"])), sorted(set(b["failed"]) - set(a["failed"]))
            detail += [f"now fails {', '.join(came)}"] if came else []
            detail += [f"now passes {', '.join(gone)}"] if gone else []
        if a["checks"] != b["checks"]:
            detail.append(f"checks {a['checks'][0]}/{a['checks'][1]} -> {b['checks'][0]}/{b['checks'][1]}")
        detail += [f"{k} {a['metrics'][k]} -> {b['metrics'][k]}"
                   for k in COUNTED if a["metrics"][k] != b["metrics"][k]]
        entry = {"id": cid, "was": a["result"], "now": b["result"], "detail": "; ".join(detail)}
        if RANK[b["result"]] < RANK[a["result"]] or (a["result"] == b["result"] and len(b["failed"]) > len(a["failed"])):
            out["worse"].append(entry)
        elif RANK[b["result"]] > RANK[a["result"]] or len(b["failed"]) < len(a["failed"]):
            out["better"].append(entry)
        else:
            out["changed"].append(entry)
    return out


def has_changes(d: dict) -> bool:
    return any(d[k] for k in ("worse", "better", "changed", "new", "removed"))


# ---- output ----

def render_text(report: dict, t: dict, problems: list[str], d: dict | None,
                baseline: str) -> str:
    lines = ["", f"Eval gate ({report['mode']} mode):"]
    for r in rows(report, t):
        got = f"{r['rate']:.0%}" if r["rate"] is not None else "n/a"
        need = "100%, hard rule" if r["kind"] == "hard" else f"{r['need']:.0%}"
        lines.append(f"  {'ok  ' if r['ok'] else 'FAIL'}  {r['scorer']:18} {got:>5} (needs {need})")
    errors, max_errors = report["summary"]["errors"], t.get("max_errors", 0)
    lines.append(f"  {'ok  ' if errors <= max_errors else 'FAIL'}  {'errors':18} {errors:>5} "
                 f"(max {max_errors})")
    lines += ["", *_diff_lines(d, baseline), ""]
    if problems:
        lines.append("Evals regressed. The gate failed because:")
        lines += [f"  - {p}" for p in problems]
    else:
        lines.append("Eval gate passed.")
    return "\n".join(lines)


def _diff_lines(d: dict | None, baseline: str) -> list[str]:
    if d is None:
        return [f"No baseline at {baseline}. Create one with --check --update-baseline."]
    if not has_changes(d):
        return [f"Same as the baseline ({baseline}), latency aside."]
    lines = [f"Compared with the baseline ({baseline}), latency aside:"]
    for key, label in (("worse", "Worse"), ("better", "Better"), ("changed", "Changed")):
        for e in d[key]:
            lines.append(f"  {label}: {e['id']} ({e['was']} -> {e['now']}) {e['detail']}".rstrip())
    if d["new"]:
        lines.append(f"  New cases: {', '.join(d['new'])}")
    if d["removed"]:
        lines.append(f"  Removed cases: {', '.join(d['removed'])}")
    return lines


def render_markdown(report: dict, t: dict, problems: list[str], d: dict | None,
                    baseline: str) -> str:
    """The scorecard for $GITHUB_STEP_SUMMARY (shown on the PR's checks page)."""
    s = report["summary"]
    head = "✅ Eval gate passed" if not problems else "❌ Evals regressed"
    md = [f"## {head}", "",
          f"{s['cases']} cases in **{report['mode']}** mode: {s['passed']} passed, "
          f"{s['failed']} failed, {s['errors']} errors."]
    if s["skipped"]:
        md.append(f"Skipped {len(s['skipped'])} cases that only run scripted.")
    if problems:
        md += ["", "**Why it failed:**", *[f"- {p}" for p in problems]]
    md += ["", "| Scorer | Kind | Passed | Rate | Needs | |", "|---|---|---|---|---|---|"]
    for r in rows(report, t):
        got = f"{r['rate']:.0%}" if r["rate"] is not None else "n/a"
        md.append(f"| `{r['scorer']}` | {r['kind']} | {r['passed']}/{r['total']} | {got} | "
                  f"{r['need']:.0%} | {'✅' if r['ok'] else '❌'} |")
    md += ["", "### Against the baseline", "", *_diff_lines(d, baseline)]
    md += ["", "<details><summary>Every case</summary>", "",
           "| Case | Result | Checks | Model / tool calls | Tokens in/out |", "|---|---|---|---|---|"]
    for c in report["cases"]:
        m = c.get("metrics") or {}
        failed = [x["name"] for x in c["scores"] if not x["passed"]]
        res = c["result"] + (f" ({', '.join(failed)})" if failed else "")
        md.append(f"| `{c['id']}` | {res} | {sum(x['passed'] for x in c['scores'])}/{len(c['scores'])} | "
                  f"{m.get('model_calls', '-')} / {m.get('tool_calls', '-')} | "
                  f"{m.get('input_tokens', '-')}/{m.get('output_tokens', '-')} |")
    md += ["", "</details>", ""]
    return "\n".join(md)
