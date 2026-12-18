"""Grounding checks: is every fact in the model's prose something a tool returned?

Triage validates the model's structured output field by field (see triage.py),
but the model also writes free text for the merchant: the triage `summary` and
`run_agent` answers. This module checks that text against the run's tool
results. It never edits the text: a caller that finds a problem replaces the
whole text with one it wrote itself (patching model prose would be a second,
untested model).

The rules, and why:

- **Order IDs: strict.** Every order ID in the text (`ORD-1074`, `ord_1074`,
  any case, `-` or `_`) must be one a tool returned in this run, compared in
  canonical form (`tools.normalize_order_id`). Writing `ord_1074` for
  `ORD-1074` is fine; `ORD-9999` is not.
- **Amounts: exact, with whole-rupee rounding.** An amount is a number with a
  currency marker: `₹2,097`, `Rs. 2097.00`, `2097 INR`, `2,097 rupees`. It is
  read with the same allow-list as the data (`tools.normalize_amount`), so
  `₹2,097` and `Rs. 2097.00` are the same amount. It must match an allowed
  value (see `summary_problems`):
  - written with paise (`₹2,096.50`): equal to the paisa;
  - written in whole rupees (`₹2,097`): within ₹0.50, i.e. the value rounded
    to the rupee.
  Anything looser (`about ₹2,100`, `₹2.1k`, `₹1.2 lakh`) does not match and
  fails closed. A merchant reads a rupee figure as a fact, and a summary that
  says ₹2,100 when the real figure is ₹2,097 makes them doubt every number on
  the screen.
- **Bare numbers are not checked.** "4 failed orders" or "the last 7 days" are
  counts and windows, not amounts, and the items list next to the summary
  shows the count anyway. A number only counts as an amount if it carries a
  currency marker.

Known gap: an order written without its prefix ("order #1074") is not
recognised as an order ID, so it is not checked.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from merchant_ops.tools import normalize_amount

# Every order-ID spelling `tools.normalize_order_id` accepts: ORD-1001, ord_1001, Ord-1001.
ORDER_ID_RE = re.compile(r"\bord[-_](\d+)\b", re.IGNORECASE)

# A currency marker before or after a number. The number is captured loosely
# (it must start and end with a digit, so a trailing comma or full stop is left
# out) and then parsed strictly by `normalize_amount`, so "₹1,2345" is reported
# as unreadable instead of being read as ₹1,234.
_NUM = r"\d(?:[\d,]*\d)?(?:\.\d+)?"
AMOUNT_RE = re.compile(
    rf"(?:₹|\brs\.?|\binr\b)\s*(?P<pre>{_NUM})(?![\d,.]*\d)"
    rf"|(?<![\d.,])(?P<post>{_NUM})\s*(?:inr|rupees?)\b",
    re.IGNORECASE,
)

PAISA = 0.005
RUPEE = 0.5


def order_ids_in(text: Any) -> set[str]:
    """Every order ID mentioned in a piece of text (or JSON-able value), canonical form."""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    return {f"ORD-{n}" for n in ORDER_ID_RE.findall(text)}


def amounts_in(text: str) -> list[tuple[str, float | None, bool]]:
    """Every INR amount in `text`: (as written, value, written with paise?).

    Value None means a currency marker with a number that isn't a valid amount.
    """
    out = []
    for m in AMOUNT_RE.finditer(text or ""):
        num = m["pre"] or m["post"]
        out.append((m.group(0).strip(), normalize_amount(num), "." in num))
    return out


def amount_matches(value: float, with_paise: bool, allowed: Iterable[float]) -> bool:
    """Equal to the paisa if written with paise, else within half a rupee (whole-rupee rounding)."""
    tolerance = PAISA if with_paise else RUPEE
    return any(abs(value - a) <= tolerance + 1e-9 for a in allowed)


def inr_values(data: Any) -> set[float]:
    """Every number under a key ending in `_inr`, at any depth of a tool result."""
    found: set[float] = set()
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).endswith("_inr") and isinstance(value, (int, float)) \
                    and not isinstance(value, bool):
                found.add(float(value))
            else:
                found |= inr_values(value)
    elif isinstance(data, list):
        for value in data:
            found |= inr_values(value)
    return found


def tool_results(trace: list[dict]) -> list[Any]:
    """The parsed result of every tool call in a run_agent trace (unparseable ones skipped)."""
    out = []
    for call in trace:
        try:
            out.append(json.loads(call.get("result") or "null"))
        except (TypeError, ValueError):
            continue
    return out


def check_text(text: str, *, known_ids: set[str],
               allowed_amounts: Iterable[float] | None) -> dict:
    """Check free text against the facts. Returns {"order_ids": [...], "amounts": [...]}.

    Both lists hold what was *not* grounded (empty lists = grounded). Order IDs
    are canonical; amounts are as written. `allowed_amounts=None` skips the
    amount check.
    """
    bad_ids = sorted(order_ids_in(text) - known_ids)
    bad_amounts: list[str] = []
    if allowed_amounts is not None:
        allowed = list(allowed_amounts)
        for written, value, with_paise in amounts_in(text):
            if value is None or not amount_matches(value, with_paise, allowed):
                bad_amounts.append(written)
    return {"order_ids": bad_ids, "amounts": bad_amounts}


def summary_problems(summary: str, *, orders: dict[str, dict], items: list[dict],
                     trace: list[dict]) -> dict:
    """Check a triage summary. See the module docstring for the rules.

    Allowed order IDs: every order a tool returned in this run (`orders`, from
    the trace). Allowed amounts:
    - any `*_inr` value in any tool result of the run (each order's amount_inr),
    - the total of the items shown to the merchant,
    - the total of every failed order fetched (may differ from the shown total
      if the model listed fewer),
    - the total per failure reason of the items shown ("₹1,598 of it from
      wrong UPI PINs").
    """
    allowed: set[float] = set()
    for result in tool_results(trace):
        allowed |= inr_values(result)
    allowed.add(round(sum(i.get("amount_inr") or 0 for i in items), 2))
    allowed.add(round(sum(o.get("amount_inr") or 0 for o in orders.values()), 2))
    by_reason: dict[str, float] = {}
    for i in items:
        reason = i.get("failure_reason") or "UNKNOWN"
        by_reason[reason] = by_reason.get(reason, 0.0) + (i.get("amount_inr") or 0)
    allowed |= {round(v, 2) for v in by_reason.values()}
    return check_text(summary, known_ids=set(orders), allowed_amounts=allowed)


def describe(problems: dict) -> str:
    """One line for people, e.g. "order ID ORD-9999 and amount ₹52,000 not returned by any tool"."""
    parts = []
    if problems["order_ids"]:
        parts.append(("order ID " if len(problems["order_ids"]) == 1 else "order IDs ")
                     + ", ".join(problems["order_ids"]))
    if problems["amounts"]:
        parts.append(("amount " if len(problems["amounts"]) == 1 else "amounts ")
                     + ", ".join(problems["amounts"]))
    return " and ".join(parts) + " not returned by any tool"
