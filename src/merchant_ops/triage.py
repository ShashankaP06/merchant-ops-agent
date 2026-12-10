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
every such problem is listed in `issues` so we can measure it later (evals).

Still read-only: this only *suggests* recoveries. `actions.propose_from_triage`
turns them into pending proposals that a person must approve before anything
is sent.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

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
- Never show internal error text, commands or file paths. If data is unavailable,
  reply with {{"summary": "The payment data is unavailable right now.", "items": []}}.
"""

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


def _failed_orders_from_trace(trace: list[dict]) -> dict[str, dict]:
    """Every order get_failed_payments really returned in this run, by order_id, in order."""
    seen: dict[str, dict] = {}
    for call in trace:
        if call["name"] != "get_failed_payments":
            continue
        try:
            result = json.loads(call["result"])
        except (TypeError, ValueError):
            continue
        for item in result.get("items", []) if isinstance(result, dict) else []:
            if isinstance(item, dict) and item.get("order_id"):
                seen.setdefault(item["order_id"], item)
    return seen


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
    total = sum(i["amount_inr"] or 0 for i in items)
    return f"{len(items)} failed orders worth ₹{total:,.2f} need a recovery step."


def triage_failed_payments(client: ChatClient, since_days: int = 30, limit: int = 10, *,
                           db_path=None, now: datetime | None = None,
                           max_steps: int = 6) -> dict:
    """Ask the agent to triage failed payments, then validate everything it says.

    Returns {"status", "summary", "items", "issues", "run"}:
    - status: "ok" (model output used), "fallback" (model output unusable, so
      items come from the tool data and the playbook alone) or "error" (no
      failed-payment data was fetched at all),
    - items: one per failed order, facts from the tools, recovery from PLAYBOOK,
    - issues: every problem found in the model's output (invented order IDs,
      unknown or wrong recovery actions, omitted orders, bad JSON),
    - run: steps, stop_reason, provider and tool-call count, for debugging.
    """
    question = (f"Triage failed payments from the last {since_days} days. "
                f"Use since_days={since_days} and limit={limit}.")
    result = run_agent(question, client, system_prompt=TRIAGE_PROMPT, max_steps=max_steps,
                       db_path=db_path, now=now)
    run = {"steps": result["steps"], "stop_reason": result["stop_reason"],
           "provider": result["provider"], "tool_calls": len(result["tool_calls"])}

    orders = _failed_orders_from_trace(result["tool_calls"])
    issues: list[dict] = []

    if not orders:
        problem = ("every LLM provider failed (details in the log)"
                   if result["stop_reason"] == "llm_unavailable"
                   else "no failed-payment data was fetched")
        return {"status": "error", "summary": UNAVAILABLE, "items": [],
                "issues": [{"problem": problem}], "run": run}

    try:
        if result["stop_reason"] != "answered":
            raise ValueError(f"agent stopped with {result['stop_reason']}")
        parsed = parse_json_answer(result["answer"])
        if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
            raise ValueError("answer has no items list")
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        issues.append({"problem": f"unusable model output: {exc}"})
        items = [_item(o, "") for o in list(orders.values())[:limit]]
        return {"status": "fallback", "summary": _code_summary(items), "items": items,
                "issues": issues, "run": run}

    items: list[dict] = []
    done: set[str] = set()
    for raw in parsed["items"]:
        if not isinstance(raw, dict):
            issues.append({"problem": "item is not an object", "item": raw})
            continue
        order_id = str(raw.get("order_id", ""))
        if order_id not in orders:
            issues.append({"order_id": order_id,
                           "problem": "order ID was not returned by any tool; dropped"})
            continue
        if order_id in done:
            issues.append({"order_id": order_id, "problem": "duplicate item; dropped"})
            continue

        item = _item(orders[order_id], str(raw.get("rationale") or "").strip())
        suggested = raw.get("recovery")
        if suggested != item["recovery"]:
            # The model's rationale argued for a different action; don't show it.
            item["rationale"] = RECOVERY_ACTIONS[item["recovery"]]
        if suggested not in RECOVERY_ACTIONS:
            issues.append({"order_id": order_id,
                           "problem": f"unknown recovery action {suggested!r}; "
                                      f"used playbook action {item['recovery']!r}"})
        elif suggested != item["recovery"]:
            issues.append({"order_id": order_id,
                           "problem": f"recovery {suggested!r} does not match the playbook "
                                      f"for {item['failure_reason']}; used {item['recovery']!r}"})
        items.append(item)
        done.add(order_id)

    # Orders the tools returned but the model skipped still get a recovery step.
    for order_id, order in orders.items():
        if len(items) >= limit:
            break
        if order_id not in done:
            issues.append({"order_id": order_id,
                           "problem": "omitted by the model; added from the playbook"})
            items.append(_item(order, ""))
            done.add(order_id)

    items = items[:limit]
    summary = str(parsed.get("summary") or "").strip() or _code_summary(items)
    return {"status": "ok", "summary": summary, "items": items, "issues": issues, "run": run}
