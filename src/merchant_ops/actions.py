"""Proposed recovery actions: triage suggestions turned into things a person can approve.

Triage (`triage.py`) only *suggests* a recovery per failed order. This module
stores each suggestion as a **proposal**: a row with an ID, the facts it is
based on, the exact message that would be sent, and a status. Every proposal
starts as `pending`. Approving (ticket #15) and sending (ticket #16) come later;
nothing here sends anything.

Design rules:

- **Our store, not the merchant's.** Proposals live in their own SQLite file
  (`data/actions.db`, or `$ACTIONS_DB`). The merchant DB stays read-only
  (`tools.connect` opens it with `mode=ro`), so the agent never gets write
  access to the customer's data, even to record a suggestion.
- **Code writes the customer message, not the model.** `MESSAGE_TEMPLATES` has
  one fixed, reviewable template per recovery action, filled only with facts
  the tools returned (order ID, amount, reason). The model's rationale is kept
  for the approver but never reaches the customer. No contact details are
  stored: they are looked up at send time (ticket #16).
- **Idempotency is enforced by the database.** A `UNIQUE(order_id, recovery,
  failed_at)` constraint plus `INSERT ... ON CONFLICT DO NOTHING` means one
  proposal per failure, however many times triage runs and even if two runs
  race. `failed_at` is the order's latest failed attempt: re-running triage on
  the same failure is a no-op, while a *new* failed attempt on the same order
  gets a new proposal.

Run:  python -m merchant_ops.actions propose --since-days 30 --limit 10
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from merchant_ops.seed_db import resolve_db_path
from merchant_ops.triage import PLAYBOOK, RECOVERY_ACTIONS

DEFAULT_ACTIONS_DB = Path(__file__).resolve().parents[2] / "data" / "actions.db"

# Left in customer messages as-is. The sender (ticket #16) replaces it with a
# real link; the approver sees exactly where the link will go.
PAYMENT_LINK = "{payment_link}"

# Who a proposal's message is for. Customers get recovery messages; the team
# gets the orders a person needs to look at.
AUDIENCES = ("customer", "team")

# Recovery action -> (audience, template). Fields: {order_id}, {amount},
# {failure_reason}, {customer_id}. Doubled braces survive formatting, so
# {{payment_link}} becomes the PAYMENT_LINK placeholder.
MESSAGE_TEMPLATES: dict[str, tuple[str, str]] = {
    "send_reminder_later": (
        "customer",
        "Hi, your payment of {amount} for order {order_id} didn't go through. "
        "Your order is saved. Whenever you're ready, you can complete the payment "
        "here: {{payment_link}}"),
    "retry_payment": (
        "customer",
        "Hi, your payment of {amount} for order {order_id} didn't go through because "
        "of a temporary problem at your bank. We'll try it again shortly, so you "
        "don't need to do anything."),
    "ask_update_card": (
        "customer",
        "Hi, your payment of {amount} for order {order_id} didn't go through because "
        "the card has expired. Please pay with an updated card or another method "
        "here: {{payment_link}}"),
    "send_new_payment_link": (
        "customer",
        "Hi, your UPI payment of {amount} for order {order_id} didn't go through "
        "because the UPI PIN was incorrect. Here is a fresh payment link, where you "
        "can also choose another method: {{payment_link}}"),
    "flag_for_human": (
        "team",
        "Order {order_id} ({amount}, customer {customer_id}) failed with reason "
        "{failure_reason}. The playbook has no safe automatic step: please take a look."),
}

# Triage results that may become proposals. "fallback" is allowed: its items
# come entirely from the tools and the playbook (only the model's summary and
# rationale were unusable), and the customer message comes from our templates
# either way. "error" means no failed-payment data was fetched, so there is
# nothing trustworthy to propose.
PROPOSABLE_TRIAGE_STATUSES = ("ok", "fallback")

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
    id             INTEGER PRIMARY KEY,
    order_id       TEXT    NOT NULL,
    customer_id    INTEGER,
    amount_inr     REAL,
    failure_reason TEXT    NOT NULL,
    failed_at      TEXT    NOT NULL,   -- latest failed attempt this proposal answers
    recovery       TEXT    NOT NULL,
    audience       TEXT    NOT NULL CHECK (audience IN ('customer', 'team')),
    message        TEXT    NOT NULL,   -- exactly what would be sent
    rationale      TEXT,               -- for the approver only, never sent
    triage_status  TEXT    NOT NULL,   -- ok | fallback: was the rationale model-written?
    status         TEXT    NOT NULL DEFAULT 'pending',
    created_at     TEXT    NOT NULL,
    UNIQUE (order_id, recovery, failed_at)
);
"""


def resolve_actions_path(store: str | Path | None = None) -> Path:
    """Where the proposals live: explicit argument, then $ACTIONS_DB, then DEFAULT_ACTIONS_DB."""
    return Path(store or os.environ.get("ACTIONS_DB") or DEFAULT_ACTIONS_DB)


def connect_store(store: str | Path | None = None) -> sqlite3.Connection:
    """Open (creating if needed) the writable proposals store.

    Refuses to open the merchant DB: that one stays read-only, and a
    misconfigured $ACTIONS_DB must not become a way to write to it.
    """
    path = resolve_actions_path(store)
    if path.resolve() == resolve_db_path().resolve():
        raise ValueError("the actions store must not be the merchant DB")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _rupees(amount: float | None) -> str:
    return f"₹{amount:,.2f}" if isinstance(amount, (int, float)) else "the amount due"


def render_message(item: dict) -> tuple[str, str]:
    """(audience, message text) for a triage item, from code templates and tool facts only."""
    audience, template = MESSAGE_TEMPLATES[item["recovery"]]
    return audience, template.format(order_id=item["order_id"],
                                     amount=_rupees(item.get("amount_inr")),
                                     failure_reason=item["failure_reason"],
                                     customer_id=item.get("customer_id"))


def _skip_reason(item: Any) -> str | None:
    """Why a triage item can't become a proposal, or None if it can."""
    if not isinstance(item, dict):
        return "item is not an object"
    for field in ("order_id", "failure_reason", "last_attempt_at", "recovery"):
        if not item.get(field):
            return f"missing {field}"
    if item["recovery"] not in RECOVERY_ACTIONS:
        return f"unknown recovery action {item['recovery']!r}"
    # Triage already enforces the playbook; check again because this function
    # accepts any dict, and a proposal must never carry an action code didn't pick.
    if item["recovery"] != PLAYBOOK.get(item["failure_reason"], "flag_for_human"):
        return f"recovery {item['recovery']!r} does not match the playbook"
    return None


def propose_from_triage(triage_result: dict, *, store: str | Path | None = None,
                        now: datetime | None = None) -> dict:
    """Store each triage item as a `pending` proposal, at most once per failure.

    Returns {"created": [...], "already_proposed": [...], "skipped": [...]}:
    created and already_proposed hold proposal rows (as dicts), skipped holds
    {"order_id", "problem"} for items that could not be proposed. A triage
    result whose status is not in PROPOSABLE_TRIAGE_STATUSES creates nothing.
    """
    out: dict[str, list] = {"created": [], "already_proposed": [], "skipped": []}
    status = triage_result.get("status")
    if status not in PROPOSABLE_TRIAGE_STATUSES:
        out["skipped"].append({"order_id": None,
                               "problem": f"triage status {status!r}: nothing to propose"})
        return out

    created_at = (now or datetime.now()).isoformat(timespec="seconds")
    with closing(connect_store(store)) as con, con:  # one transaction for the batch
        for item in triage_result.get("items") or []:
            problem = _skip_reason(item)
            if problem:
                order_id = item.get("order_id") if isinstance(item, dict) else None
                out["skipped"].append({"order_id": order_id, "problem": problem})
                continue
            audience, message = render_message(item)
            cur = con.execute(
                """INSERT INTO proposals (order_id, customer_id, amount_inr, failure_reason,
                       failed_at, recovery, audience, message, rationale, triage_status,
                       created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (order_id, recovery, failed_at) DO NOTHING""",
                (item["order_id"], item.get("customer_id"), item.get("amount_inr"),
                 item["failure_reason"], item["last_attempt_at"], item["recovery"],
                 audience, message, item.get("rationale"), status, created_at))
            row = con.execute(
                "SELECT * FROM proposals WHERE order_id = ? AND recovery = ? AND failed_at = ?",
                (item["order_id"], item["recovery"], item["last_attempt_at"])).fetchone()
            out["created" if cur.rowcount == 1 else "already_proposed"].append(dict(row))
    return out


def list_proposals(*, store: str | Path | None = None, status: str | None = None) -> list[dict]:
    """Proposals, oldest first, optionally filtered by status."""
    with closing(connect_store(store)) as con:
        if status:
            rows = con.execute("SELECT * FROM proposals WHERE status = ? ORDER BY id",
                               (status,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM proposals ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def main(argv: list[str] | None = None) -> int:
    """CLI: `python -m merchant_ops.actions propose --since-days 30 --limit 10`."""
    import argparse
    import json
    import logging
    import sys

    from merchant_ops.providers import LLMClient
    from merchant_ops.triage import triage_failed_payments

    parser = argparse.ArgumentParser(prog="python -m merchant_ops.actions")
    sub = parser.add_subparsers(dest="command", required=True)
    pro = sub.add_parser("propose", help="Run triage and store its suggestions as "
                                         "pending proposals (sends nothing).")
    pro.add_argument("--since-days", type=int, default=30, help="Look-back window (1-365).")
    pro.add_argument("--limit", type=int, default=10, help="Max orders to triage (1-50).")
    args = parser.parse_args(argv)

    if not 1 <= args.since_days <= 365:
        parser.error("--since-days must be between 1 and 365")
    if not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50")

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")

    triage = triage_failed_payments(LLMClient(), since_days=args.since_days, limit=args.limit)
    result = propose_from_triage(triage)
    brief = ("order_id", "amount_inr", "recovery", "audience", "message", "status")
    print(json.dumps({
        "triage_status": triage["status"],
        "created": [{"id": p["id"], **{k: p[k] for k in brief}} for p in result["created"]],
        "already_proposed": [{"id": p["id"], "order_id": p["order_id"], "status": p["status"]}
                             for p in result["already_proposed"]],
        "skipped": result["skipped"],
    }, indent=2, ensure_ascii=False))
    print(f"{len(result['created'])} new proposal(s), "
          f"{len(result['already_proposed'])} already proposed. Nothing was sent.",
          file=sys.stderr)
    if triage["status"] == "error":
        return 2 if triage["run"]["stop_reason"] == "llm_unavailable" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
