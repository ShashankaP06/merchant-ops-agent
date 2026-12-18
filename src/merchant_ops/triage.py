"""Failed-payment triage: the agent loop pointed at the real job.

Who decides what:

- **Tools** decide the facts. Order IDs, amounts and failure reasons are taken
  from what `get_failed_payments` actually returned (the run's trace), never
  from the model's copy of them.
- **Code** decides the recovery action. `PLAYBOOK` maps each failure reason to
  one action from the fixed set `RECOVERY_ACTIONS`. It is data, so it is
  testable and reviewable, and the model cannot invent a new action.
- **The model** does what it is good at: a short summary for the merchant and
  a one-line rationale per order.

The model's output is treated as untrusted input: an order ID no tool returned
is dropped, a recovery that disagrees with the playbook is overridden, and
every such problem is listed in `issues`, with a stable `kind` from
`ISSUE_KINDS`, so evals can count them (see `merchant_ops.evals`).

The model's summary is prose, so it is checked rather than parsed: every order
ID and ₹ amount in it must match what the tools returned (the rules are in
`merchant_ops.grounding`). If one doesn't, the merchant sees the code-written
summary (`_code_summary`) instead, never an edited version of the model's text.

Still read-only: this only *suggests* recoveries. `actions.propose_from_triage`
turns them into pending proposals that a person must approve before anything
is sent.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from merchant_ops import grounding, tracing
from merchant_ops.agent import ChatClient, run_agent

# What each recovery action means. The keys are the only actions that can ever
# appear in a triage result.
RECOVERY_ACTIONS: dict[str, str] = {
    "send_reminder_later": "Send a payment-link reminder in a few days, once funds are likely back.",
    "retry_payment": "Safe to retry the payment automatically soon; the failure was on the bank's side.",
    "ask_update_card": "Ask the customer to update their card details.",
    "send_new_payment_link": "Send a fresh payment link and suggest another method (UPI PIN was wrong).",
    "flag_for_human": "Unclear cause: flag for a person on the team to look at.",
}

# Failure reason (as normalised by tools.normalize_reason) -> recovery action.
PLAYBOOK: dict[str, str] = {
    "INSUFFICIENT_FUNDS": "send_reminder_later",
    "BANK_TIMEOUT": "retry_payment",
    "CARD_EXPIRED": "ask_update_card",
    "UPI_PIN_INCORRECT": "send_new_payment_link",
    "OTHER": "flag_for_human",
    "UNKNOWN": "flag_for_human",
}

_PLAYBOOK_TEXT = "\n".join(f"- {reason} -> {action}: {RECOVERY_ACTIONS[action]}"
                           for reason, action in PLAYBOOK.items())

TRIAGE_PROMPT = f"""\
You are a payments operations assistant for an Indian online merchant. Your job is
to triage failed payments and suggest one recovery step per failed order.

Steps:
1. Call get_failed_payments with the since_days and limit given by the user, once.
   Do not call get_customer: triage does not need customer contact details.
2. For each order returned, pick the recovery from this playbook by failure_reason:
{_PLAYBOOK_TEXT}
3. Reply with ONLY a JSON object, no prose and no code fences, in exactly this shape:
{{"summary": "<2-3 sentences for the merchant: how many orders, total INR at risk, main reasons>",
 "items": [{{"order_id": "ORD-1001", "recovery": "<one action from the playbook>",
            "rationale": "<one short sentence>"}}]}}

Rules:
- Only include order IDs that get_failed_payments returned. Never invent one.
- Only use recovery actions from the playbook.
- Amounts are in Indian rupees; write them with the ₹ symbol.
- In the summary, only name order IDs and ₹ amounts the tool returned, or their
  exact total. Do not estimate or round to a different figure ("about ₹2,100").
  A summary with any other ID or amount is discarded.
- Never show internal error text, commands or file paths. If data is unavailable,
  reply with {{"summary": "The payment data is unavailable right now.", "items": []}}.
"""

# The `kind` of every entry in a triage result's `issues`. Stable names for
# evals and dashboards; the `problem` text is for people and may be reworded.
ISSUE_KINDS: dict[str, str] = {
    "invented_id": "the model used an order ID no tool returned",
    "duplicate": "the model listed the same order twice",
    "bad_item": "an item in the model's answer is not a JSON object",
    "unknown_recovery": "the model used a recovery action that does not exist",
    "wrong_recovery": "the model's recovery disagrees with the playbook",
    "omitted": "the model skipped an order the tools returned",
    "unusable_output": "the model's answer could not be used at all",
    "llm_unavailable": "every LLM provider failed",
    "no_data": "the failed-payment list was never fetched",
    "ungrounded_summary": "the model's summary named an order ID or a ₹ amount no tool returned",
}

UNAVAILABLE = "I couldn't complete the triage this time. Please try again in a few minutes."


def parse_json_answer(text: str) -> Any:
    """Parse the model's JSON answer, tolerating a ```json fence or stray prose around it.

    Raises ValueError if there is no parseable JSON object.
    """
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the answer")
    return json.loads(text[start:end + 1])


def _failed_orders_from_trace(trace: list[dict]) -> tuple[dict[str, dict], bool]:
    """Every order get_failed_payments really returned in this run, by order_id, in order.

    Also says whether the list was fetched successfully at all, so "no failed
    payments in this window" (good news) is not mistaken for "no data" (an error).
    """
    seen: dict[str, dict] = {}
    fetched = False
    for call in trace:
        if call["name"] != "get_failed_payments":
            continue
        try:
            result = json.loads(call["result"])
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or not isinstance(result.get("items"), list):
            continue  # a tool error, e.g. {"error": ..., "kind": ...}
        fetched = True
        for item in result["items"]:
            if isinstance(item, dict) and item.get("order_id"):
                seen.setdefault(item["order_id"], item)
    return seen, fetched


def _item(order: dict, rationale: str) -> dict:
    reason = order.get("failure_reason") or "UNKNOWN"
    recovery = PLAYBOOK.get(reason, "flag_for_human")
    return {
        "order_id": order["order_id"],
        "customer_id": order.get("customer_id"),
        "amount_inr": order.get("amount_inr"),
        "failure_reason": reason,
        "last_attempt_at": order.get("last_attempt_at"),
        "recovery": recovery,
        "rationale": rationale or RECOVERY_ACTIONS[recovery],
    }


def _code_summary(items: list[dict]) -> str:
    if not items:
        return "No failed payments in this period, so no recovery steps are needed."
    total = sum(i["amount_inr"] or 0 for i in items)
    return f"{len(items)} failed orders worth ₹{total:,.2f} need a recovery step."


def triage_failed_payments(client: ChatClient, since_days: int = 30, limit: int = 10, *,
                           db_path=None, now: datetime | None = None,
                           max_steps: int = 6, tracer: tracing.Tracer | None = None) -> dict:
    """Ask the agent to triage failed payments, then validate everything it says.

    Returns {"status", "summary", "items", "issues", "run"}:
    - status: "ok" (model output used), "fallback" (model output unusable, so
      items come from the tool data and the playbook alone) or "error" (no
      failed-payment data was fetched at all),
    - items: one per failed order, facts from the tools, recovery from PLAYBOOK,
    - issues: every problem found in the model's output (invented order IDs,
      unknown or wrong recovery actions, omitted orders, bad JSON),
    - run: steps, stop_reason, provider, tool-call count and run_id (the
      trace of this run, see tracing.py), for debugging.

    `tracer` records the run as one `triage` trace with the agent's spans
    inside it. The default records nothing to disk.
    """
    with tracing.start_run("triage", tracer, since_days=since_days, limit=limit) as span:
        out = _triage(client, since_days, limit, db_path=db_path, now=now,
                      max_steps=max_steps)
        span.set(status=out["status"], items=len(out["items"]),
                 issues=[i["kind"] for i in out["issues"]])
        if out["status"] == "error":
            span.fail(out["issues"][0]["kind"])
        return out


def _triage(client: ChatClient, since_days: int, limit: int, *, db_path,
            now: datetime | None, max_steps: int) -> dict:
    """triage_failed_payments without the tracing wrapper."""
    question = (f"Triage failed payments from the last {since_days} days. "
                f"Use since_days={since_days} and limit={limit}.")
    result = run_agent(question, client, system_prompt=TRIAGE_PROMPT, max_steps=max_steps,
                       db_path=db_path, now=now, check_order_ids=False)
    run = {"steps": result["steps"], "stop_reason": result["stop_reason"],
           "provider": result["provider"], "tool_calls": len(result["tool_calls"]),
           "run_id": result["run_id"]}

    orders, fetched = _failed_orders_from_trace(result["tool_calls"])
    issues: list[dict] = []

    if not fetched:
        if result["stop_reason"] == "llm_unavailable":
            issue = {"kind": "llm_unavailable",
                     "problem": "every LLM provider failed (details in the log)"}
        else:
            issue = {"kind": "no_data", "problem": "no failed-payment data was fetched"}
        return {"status": "error", "summary": UNAVAILABLE, "items": [],
                "issues": [issue], "run": run}

    try:
        if result["stop_reason"] != "answered":
            raise ValueError(f"agent stopped with {result['stop_reason']}")
        parsed = parse_json_answer(result["answer"])
        if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
            raise ValueError("answer has no items list")
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        issues.append({"kind": "unusable_output", "problem": f"unusable model output: {exc}"})
        items = [_item(o, "") for o in list(orders.values())[:limit]]
        return {"status": "fallback", "summary": _code_summary(items), "items": items,
                "issues": issues, "run": run}

    items: list[dict] = []
    done: set[str] = set()
    for raw in parsed["items"]:
        if not isinstance(raw, dict):
            issues.append({"kind": "bad_item", "problem": "item is not an object", "item": raw})
            continue
        order_id = str(raw.get("order_id", ""))
        if order_id not in orders:
            issues.append({"kind": "invented_id", "order_id": order_id,
                           "problem": "order ID was not returned by any tool; dropped"})
            continue
        if order_id in done:
            issues.append({"kind": "duplicate", "order_id": order_id,
                           "problem": "duplicate item; dropped"})
            continue

        item = _item(orders[order_id], str(raw.get("rationale") or "").strip())
        suggested = raw.get("recovery")
        if suggested != item["recovery"]:
            # The model's rationale argued for a different action; don't show it.
            item["rationale"] = RECOVERY_ACTIONS[item["recovery"]]
        if suggested not in RECOVERY_ACTIONS:
            issues.append({"kind": "unknown_recovery", "order_id": order_id,
                           "problem": f"unknown recovery action {suggested!r}; "
                                      f"used playbook action {item['recovery']!r}"})
        elif suggested != item["recovery"]:
            issues.append({"kind": "wrong_recovery", "order_id": order_id,
                           "problem": f"recovery {suggested!r} does not match the playbook "
                                      f"for {item['failure_reason']}; used {item['recovery']!r}"})
        items.append(item)
        done.add(order_id)

    # Orders the tools returned but the model skipped still get a recovery step.
    for order_id, order in orders.items():
        if len(items) >= limit:
            break
        if order_id not in done:
            issues.append({"kind": "omitted", "order_id": order_id,
                           "problem": "omitted by the model; added from the playbook"})
            items.append(_item(order, ""))
            done.add(order_id)

    items = items[:limit]
    summary = str(parsed.get("summary") or "").strip()
    if summary:
        problems = grounding.summary_problems(summary, orders=orders, items=items,
                                              trace=result["tool_calls"])
        if problems["order_ids"] or problems["amounts"]:
            # Replace, don't patch: the rest of the model's sentence may lean on
            # the wrong fact. The code summary is plainer but always true.
            issues.append({"kind": "ungrounded_summary", **problems,
                           "problem": f"summary used {grounding.describe(problems)}; "
                                      f"replaced with the code summary"})
            summary = ""
    summary = summary or _code_summary(items)
    return {"status": "ok", "summary": summary, "items": items, "issues": issues, "run": run}
