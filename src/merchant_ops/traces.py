"""Read the traces written by `tracing.py`.

    python -m merchant_ops.traces list                 # recent runs, newest first
    python -m merchant_ops.traces list --limit 50
    python -m merchant_ops.traces show <run_id>        # the span tree with timings
    python -m merchant_ops.traces show 3f2a9c          # a unique prefix is enough
    python -m merchant_ops.traces show <run_id> --json # the raw trace

Reads `data/traces.jsonl` (or `$TRACES_PATH`, or `--file`). A damaged line is
skipped with a warning, so one bad write never hides the other runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from merchant_ops import tracing

# Short names for the tree view. The file keeps the OpenTelemetry names.
_ALIASES = {
    tracing.PROVIDER: "provider",
    tracing.REQUEST_MODEL: "model",
    tracing.RESPONSE_MODEL: "model",
    tracing.INPUT_TOKENS: "in_tokens",
    tracing.OUTPUT_TOKENS: "out_tokens",
    tracing.FINISH_REASONS: "finish",
    tracing.TOOL_NAME: "tool",
    tracing.HTTP_STATUS: "http",
    tracing.ERROR_TYPE: "error",
}
# Shown in --json only: noise in a tree.
_HIDDEN = {tracing.OPERATION, tracing.TOOL_CALL_ID, "error.message"}
_MAX_SHOWN = 80


def read_traces(path: str | Path | None = None) -> tuple[list[dict], int]:
    """(every readable trace in file order, number of damaged lines skipped)."""
    path = tracing.resolve_traces_path(path)
    if not path.exists():
        return [], 0
    traces, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(rec, dict) and rec.get("run_id") and isinstance(rec.get("spans"), list):
            traces.append(rec)
        else:
            bad += 1
    return traces, bad


def find(traces: list[dict], run_id: str) -> list[dict]:
    """Traces whose run ID is `run_id` or starts with it."""
    exact = [t for t in traces if t["run_id"] == run_id]
    return exact or [t for t in traces if t["run_id"].startswith(run_id)]


def _provider(rec: dict) -> str:
    for s in rec["spans"]:
        if s.get("name") == tracing.CHAT and s["attributes"].get(tracing.PROVIDER):
            return str(s["attributes"][tracing.PROVIDER])
    return "-"


def _ms(value: Any) -> str:
    return f"{value:,.0f} ms" if isinstance(value, (int, float)) else "? ms"


def render_list(traces: list[dict]) -> str:
    if not traces:
        return "No traces yet."
    rows = [("STARTED (UTC)", "RUN ID", "NAME", "STATUS", "DURATION", "MODEL", "TOOLS",
             "TOKENS IN/OUT", "PROVIDER")]
    for t in traces:
        tot = t.get("totals") or tracing.totals(t["spans"])
        rows.append((str(t.get("started_at", ""))[:19], t["run_id"], str(t.get("name")),
                     str(t.get("status")), _ms(t.get("duration_ms")),
                     str(tot["model_calls"]), str(tot["tool_calls"]),
                     f"{tot['input_tokens']}/{tot['output_tokens']}", _provider(t)))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def _attrs(span: dict) -> str:
    parts = []
    for key, value in (span.get("attributes") or {}).items():
        if key in _HIDDEN or value is None or value == []:
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if len(text) > _MAX_SHOWN:
            text = text[:_MAX_SHOWN] + "…"
        parts.append(f"{_ALIASES.get(key, key)}={text}")
    return "  ".join(parts)


def render_tree(rec: dict) -> str:
    """The run as an indented span tree: name, duration, status, attributes."""
    tot = rec.get("totals") or tracing.totals(rec["spans"])
    lines = [f"run {rec['run_id']}  {rec.get('name')}  {rec.get('status')}  "
             f"{_ms(rec.get('duration_ms'))}  started {rec.get('started_at')}",
             f"{tot['model_calls']} model call(s), {tot['tool_calls']} tool call(s), "
             f"tokens in/out {tot['input_tokens']}/{tot['output_tokens']}", ""]
    children: dict[Any, list[dict]] = {}
    ids = {s.get("span_id") for s in rec["spans"]}
    for s in rec["spans"]:
        parent = s.get("parent_id") if s.get("parent_id") in ids else None
        children.setdefault(parent, []).append(s)
    for kids in children.values():
        kids.sort(key=lambda s: s.get("start_ms") or 0)

    def walk(span: dict, prefix: str, last: bool, top: bool) -> None:
        branch = "" if top else ("└─ " if last else "├─ ")
        flag = "  ERROR" if span.get("status") == "error" else ""
        detail = _attrs(span)
        lines.append(f"{prefix}{branch}{span.get('name')}  {_ms(span.get('duration_ms'))}"
                     f"{flag}{'  ' + detail if detail else ''}")
        kids = children.get(span.get("span_id"), [])
        inner = prefix if top else prefix + ("   " if last else "│  ")
        for i, kid in enumerate(kids):
            walk(kid, inner, i == len(kids) - 1, False)

    for root in children.get(None, []):
        walk(root, "", True, True)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m merchant_ops.traces",
                                     description="Read agent run traces.")
    parser.add_argument("--file", help="traces file (default: $TRACES_PATH or "
                                       "data/traces.jsonl)")
    sub = parser.add_subparsers(dest="command", required=True)
    lst = sub.add_parser("list", help="Recent runs, newest first.")
    lst.add_argument("--limit", type=int, default=20)
    shw = sub.add_parser("show", help="One run's span tree.")
    shw.add_argument("run_id", help="a run ID, or a unique prefix of one")
    shw.add_argument("--json", action="store_true", help="print the raw trace")
    args = parser.parse_args(argv)

    path = tracing.resolve_traces_path(args.file)
    traces, bad = read_traces(path)
    if bad:
        print(f"warning: skipped {bad} damaged line(s) in {path}", file=sys.stderr)

    if args.command == "list":
        if not traces:
            print(f"No traces yet in {path}. Run e.g. "
                  "`python -m merchant_ops.agent triage` first.")
            return 0
        print(render_list(list(reversed(traces))[:max(args.limit, 1)]))
        return 0

    matches = find(traces, args.run_id)
    if not matches:
        print(f"error: no run {args.run_id!r} in {path}", file=sys.stderr)
        return 1
    if len(matches) > 1:
        print(f"error: {args.run_id!r} matches {len(matches)} runs; give more characters: "
              + ", ".join(t["run_id"] for t in matches[:5]), file=sys.stderr)
        return 1
    rec = matches[0]
    print(json.dumps(rec, indent=2, ensure_ascii=False) if args.json else render_tree(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
