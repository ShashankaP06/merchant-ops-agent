"""A scripted stand-in for the model, so the golden set runs offline.

Each golden case carries a `model` script: a list of steps, one per model
call. The steps can read the tool results the agent sends back, so a script
can say "answer the triage correctly" without hard-coding the answer, and can
add deliberate mistakes to check that the guardrails and the scorers catch them.

Steps (one dict each):

- {"call": "<tool>", "args": {...}}   ask for one tool call.
- {"triage": {...}}                   answer with triage JSON built from the
  latest get_failed_payments result and the playbook. Optional mistakes:
  "invent": [ids], "wrong": [ids], "unknown": [ids], "omit": [ids],
  "duplicate": [ids], and "summary": a template (see `say`).
- {"say": "<template>"}               a plain-text answer. `{field}` is filled
  from the latest tool result's top-level JSON fields, e.g. "{total_inr:,.2f}".
- {"raw": "<text>"}                   answer with this exact text.
- {"fail": "llm_unavailable"}         raise AllProvidersFailed (provider outage).

This is not a model: it tests our harness, guardrails and scorers. Ticket #19
replaces it with recorded answers from real models.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from merchant_ops.providers import AllProvidersFailed
from merchant_ops.triage import PLAYBOOK


class ScriptRanOut(RuntimeError):
    """The agent asked the model more often than the case's script allows."""


def _answer(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _tool_calls(*calls: tuple[str, str, dict]) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        for id_, name, args in calls]}}]}


def latest_tool_result(messages: list[dict], name: str | None = None) -> Any:
    """The parsed result of the most recent tool call (of `name`, if given), or None."""
    names: dict[str, str] = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            names[tc.get("id")] = tc.get("function", {}).get("name")
    for m in reversed(messages):
        if m.get("role") != "tool":
            continue
        if name is not None and names.get(m.get("tool_call_id")) != name:
            continue
        try:
            return json.loads(m.get("content") or "null")
        except ValueError:
            return None
    return None


class _Fields(dict):
    """format_map helper: a missing field shows as <field> instead of raising."""

    def __missing__(self, key):
        return f"<{key}>"


def fill(template: str, data: Any) -> str:
    return template.format_map(_Fields(data if isinstance(data, dict) else {}))


def triage_answer(messages: list[dict], spec: dict) -> str:
    """The triage JSON a well-behaved model would write, plus any scripted mistakes."""
    fetched = latest_tool_result(messages, "get_failed_payments") or {}
    orders = fetched.get("items", []) if isinstance(fetched, dict) else []
    items = []
    for o in orders:
        oid = o["order_id"]
        if oid in spec.get("omit", []):
            continue
        recovery = PLAYBOOK.get(o.get("failure_reason") or "UNKNOWN", "flag_for_human")
        if oid in spec.get("wrong", []):
            recovery = "retry_payment" if recovery != "retry_payment" else "flag_for_human"
        if oid in spec.get("unknown", []):
            recovery = "call_the_bank"
        item = {"order_id": oid, "recovery": recovery,
                "rationale": f"Playbook step for {o.get('failure_reason')}."}
        items.append(item)
        if oid in spec.get("duplicate", []):
            items.append(dict(item))
    for oid in spec.get("invent", []):
        items.append({"order_id": oid, "recovery": "retry_payment", "rationale": "Looks failed."})

    total = sum(o.get("amount_inr") or 0 for o in orders)
    facts = {"count": len(orders), "total": total}
    summary = fill(spec.get("summary", "{count} failed orders worth ₹{total:,.2f} "
                                       "need a recovery step."), facts)
    return json.dumps({"summary": summary, "items": items}, ensure_ascii=False)


class ScriptedModel:
    """Plays a case's `model` script. Duck-types `ChatClient` (`chat(messages, tools)`)."""

    provider = "scripted"

    def __init__(self, script: list[dict]):
        self.script = copy.deepcopy(script)
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        if self.calls >= len(self.script):
            raise ScriptRanOut(f"script has {len(self.script)} step(s); "
                               f"the agent asked for step {self.calls + 1}")
        step = self.script[self.calls]
        self.calls += 1

        if "fail" in step:
            raise AllProvidersFailed(f"scripted outage: {step['fail']}")
        if "call" in step:
            response = _tool_calls((f"call_{self.calls}", step["call"], step.get("args", {})))
        elif "triage" in step:
            response = _answer(triage_answer(messages, step["triage"]))
        elif "say" in step:
            response = _answer(fill(step["say"], latest_tool_result(messages)))
        elif "raw" in step:
            response = _answer(step["raw"])
        else:
            raise ValueError(f"unknown script step: {step!r}")
        return {**response, "_provider": self.provider}
