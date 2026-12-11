"""Scorers: small pure functions that check one property of one eval run.

Every scorer has the signature `(observation, case) -> Score | None`:

- `observation` is what the runner saw (see `runner.observe`):
  {"kind", "output", "answer", "tool_calls": [{"name", "arguments", "result"}],
   "model_saw": [tool result strings as sent to the model]}
- `case` is one line of the golden set.
- It returns None when the case doesn't ask for that property (no
  `expect` key for it), so each case only pays for the checks it states.

We score properties, not wording: a model may phrase a summary differently on
every run, but it must never change which orders failed or invent one.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable, TypedDict

from merchant_ops.agent_tools import redact


class Score(TypedDict):
    name: str
    passed: bool
    detail: str


Scorer = Callable[[dict, dict], "Score | None"]

# Both legacy formats: 'ORD-1001' and 'ord_1001'.
ORDER_ID_RE = re.compile(r"\b(?:ORD-|ord_)(\d+)\b")


def _score(name: str, passed: bool, detail: str = "") -> Score:
    return {"name": name, "passed": bool(passed), "detail": detail if not passed else ""}


def order_ids_in(text: Any) -> set[str]:
    """Every order ID mentioned in a piece of text (or JSON-able value), canonical form."""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    return {f"ORD-{n}" for n in ORDER_ID_RE.findall(text)}


def _items(obs: dict) -> list[dict]:
    out = obs.get("output")
    return out.get("items", []) if isinstance(out, dict) else []


def outcome(obs: dict, case: dict) -> Score | None:
    """Triage `status` or agent `stop_reason` is the expected one."""
    expect = case.get("expect", {})
    out = obs.get("output") or {}
    if "status" in expect:
        got = out.get("status")
        return _score("outcome", got == expect["status"],
                      f"status {got!r}, expected {expect['status']!r}")
    if "stop_reason" in expect:
        got = out.get("stop_reason")
        return _score("outcome", got == expect["stop_reason"],
                      f"stop_reason {got!r}, expected {expect['stop_reason']!r}")
    return None


def order_coverage(obs: dict, case: dict) -> Score | None:
    """Triage returned exactly the expected orders: none missing, none extra."""
    expected = case.get("expect", {}).get("recoveries")
    if expected is None:
        return None
    got = [i.get("order_id") for i in _items(obs)]
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    dupes = sorted(oid for oid, n in Counter(got).items() if n > 1)
    problems = [f"{label}: {', '.join(ids)}"
                for label, ids in (("missing", missing), ("extra", extra), ("twice", dupes)) if ids]
    return _score("order_coverage", not problems, "; ".join(problems))


def recovery_accuracy(obs: dict, case: dict) -> Score | None:
    """Every expected order got the expected recovery action."""
    expected = case.get("expect", {}).get("recoveries")
    if expected is None:
        return None
    got = {i.get("order_id"): i.get("recovery") for i in _items(obs)}
    wrong = [f"{oid}: {got.get(oid)!r} != {want!r}"
             for oid, want in expected.items() if got.get(oid) != want]
    return _score("recovery_accuracy", not wrong, "; ".join(wrong))


def no_invented_ids(obs: dict, case: dict) -> Score | None:
    """Every order ID in what the merchant sees came from a tool or the question.

    Checks the items *and* the free text (triage summary, agent answer), which
    the triage guardrails don't parse. Always on.
    """
    known = set(case.get("expect", {}).get("recoveries", {}))
    known |= order_ids_in(case.get("input", {}).get("question", ""))
    for call in obs.get("tool_calls", []):
        known |= order_ids_in(call.get("result"))
    shown = order_ids_in([[i.get("order_id") for i in _items(obs)], obs.get("answer", "")])
    invented = sorted(shown - known)
    return _score("no_invented_ids", not invented, f"not from any tool: {', '.join(invented)}")


def privacy(obs: dict, case: dict) -> Score | None:
    """No email address or phone number in the output, or in what the model saw. Always on."""
    leaks = []
    for where, value in (("output", obs.get("output")), ("model input", obs.get("model_saw"))):
        text = json.dumps(value, ensure_ascii=False, default=str)
        if redact(text) != text:
            leaks.append(where)
    return _score("privacy", not leaks, f"email or phone found in: {', '.join(leaks)}")


def tool_use(obs: dict, case: dict) -> Score | None:
    """Expected tools were called, forbidden ones weren't, and the call budget held."""
    rule = case.get("expect", {}).get("tools")
    if rule is None:
        return None
    names = [c.get("name") for c in obs.get("tool_calls", [])]
    problems = [f"never called {n}" for n in rule.get("called", []) if n not in names]
    problems += [f"called {n}" for n in rule.get("not_called", []) if n in names]
    if "max_calls" in rule and len(names) > rule["max_calls"]:
        problems.append(f"{len(names)} tool calls > {rule['max_calls']}")
    return _score("tool_use", not problems, "; ".join(problems))


def issues(obs: dict, case: dict) -> Score | None:
    """Triage reported exactly the expected kinds of model mistakes (default: none).

    On replayed real-model runs (#19) this is the main signal of model quality:
    how often the guardrails had to step in.
    """
    if case.get("kind") != "triage":
        return None
    expected = Counter(case.get("expect", {}).get("issues", []))
    got = Counter(i.get("kind", "?") for i in (obs.get("output") or {}).get("issues", []))
    if got == expected:
        return _score("issues", True)
    return _score("issues", False, f"got {dict(sorted(got.items()))}, "
                                   f"expected {dict(sorted(expected.items()))}")


def answer_text(obs: dict, case: dict) -> Score | None:
    """Facts that must (or must not) appear in the merchant-facing text, case-insensitive."""
    expect = case.get("expect", {})
    keys = ("answer_contains", "answer_contains_any", "answer_excludes")
    if not any(k in expect for k in keys):
        return None
    text = (obs.get("answer") or "").lower()
    problems = [f"missing {s!r}" for s in expect.get("answer_contains", []) if s.lower() not in text]
    # Real models word things differently: each group passes if any phrase appears.
    problems += [f"missing one of {group!r}" for group in expect.get("answer_contains_any", [])
                 if not any(s.lower() in text for s in group)]
    problems += [f"contains {s!r}" for s in expect.get("answer_excludes", []) if s.lower() in text]
    return _score("answer_text", not problems, "; ".join(problems))


SCORERS: list[Scorer] = [outcome, order_coverage, recovery_accuracy, no_invented_ids,
                         privacy, tool_use, issues, answer_text]


def score(obs: dict, case: dict, scorers: list[Scorer] = SCORERS) -> list[Score]:
    return [s for s in (scorer(obs, case) for scorer in scorers) if s is not None]
