"""Proposed recovery actions: triage suggestions turned into things a person can approve.

Triage (`triage.py`) only *suggests* a recovery per failed order. This module
stores each suggestion as a **proposal**: a row with an ID, the facts it is
based on, the exact message that would be sent, and a status. Every proposal
starts as `pending`, and only a person can move it on (`approve` / `reject`).
Sending comes in ticket #16; nothing here sends anything.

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
- **Status moves only along `TRANSITIONS`.** One function, `transition`, changes
  a status, with a compare-and-set UPDATE so two approvers can't both win, and
  writes an `audit_log` row in the same transaction. The audit log is
  append-only: database triggers refuse UPDATE and DELETE on it.
- **Approval re-checks the facts.** A proposal is only approved if its order
  is still failed on the same attempt it was proposed for, and the proposal is
  younger than `MAX_PROPOSAL_AGE`. Otherwise it becomes `expired`, with the
  reason in the audit log.
- **Idempotency is enforced by the database.** A partial unique index on
  `(order_id, recovery, failed_at)` plus `INSERT ... ON CONFLICT DO NOTHING`
  means one live proposal per failure, however many times triage runs and
  even if two runs race. `failed_at` is the order's latest failed attempt:
  re-running triage on the same failure is a no-op, while a *new* failed
  attempt on the same order gets a new proposal. The index ignores `expired`
  and `failed` proposals (`RETRYABLE_STATUSES`), so a stale or undeliverable
  proposal is proposed again by the next triage run if the order still needs
  it. A `rejected` one is not: a person said no to that failure.

Run:  python -m merchant_ops.actions propose --since-days 30 --limit 10
      python -m merchant_ops.actions list
      python -m merchant_ops.actions approve 3 --by asha
      python -m merchant_ops.actions reject 4 --by asha --reason "customer already called"
      python -m merchant_ops.actions log
      python -m merchant_ops.actions send [--dry-run]     (see sending.py)

Each proposal stores the `run_id` of the traced run that suggested it, so
`python -m merchant_ops.traces show <run_id>` shows why it was proposed.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from merchant_ops import tools, tracing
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
    triage_status  TEXT    NOT NULL,   -- source: ok | fallback (triage run) | tool (propose_recovery)
    status         TEXT    NOT NULL DEFAULT 'pending',
    created_at     TEXT    NOT NULL,
    run_id         TEXT                -- the traced run that suggested it (tracing.py), if any
);

-- One row per status change, including creation (from_status NULL).
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY,
    proposal_id INTEGER NOT NULL REFERENCES proposals (id),
    from_status TEXT,
    to_status   TEXT    NOT NULL,
    actor       TEXT    NOT NULL,   -- a person's name, or "triage" for creation
    at          TEXT    NOT NULL,
    note        TEXT                -- approval note, rejection or expiry reason
);

-- Append-only: history can be added to, never rewritten.
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""

# Every status a proposal can have, and the only moves between them.
# `sending` is in flight: marked before the sender is called, so a crash
# leaves a visible stuck proposal instead of a silent double send (sending.py).
STATUSES = ("pending", "approved", "rejected", "expired", "sending", "sent", "failed")
TRANSITIONS: frozenset[tuple[str, str]] = frozenset({
    ("pending", "approved"),
    ("pending", "rejected"),
    ("pending", "expired"),
    ("approved", "sending"),
    ("approved", "failed"),    # could not even try, e.g. no contact details
    ("approved", "expired"),   # e.g. the customer paid before we sent
    ("sending", "sent"),
    ("sending", "failed"),
})

# Final states that don't block a new proposal for the same failure.
RETRYABLE_STATUSES = ("expired", "failed")

# One live proposal per failure. Created after any migration (see connect_store).
_ONE_LIVE_PROPOSAL = f"""
CREATE UNIQUE INDEX IF NOT EXISTS proposals_one_live
    ON proposals (order_id, recovery, failed_at)
    WHERE status NOT IN ({", ".join(repr(s) for s in RETRYABLE_STATUSES)});
"""

# A proposal older than this is not approved: the facts it was based on are
# too old to trust, and the next triage run will propose again if still needed.
MAX_PROPOSAL_AGE = timedelta(days=3)

# Actor recorded on the audit row that creates a proposal.
TRIAGE_ACTOR = "triage"
# Actor and source recorded for proposals made through the propose_recovery tool
# (MCP clients). Approval stays a person's job either way.
TOOL_ACTOR = "propose_recovery tool"
TOOL_SOURCE = "tool"
TOOL_RATIONALE = "Proposed through the propose_recovery tool; recovery picked by the playbook."


class ProposalError(ValueError):
    """A proposal can't be found or can't change status. The message is safe to show."""


class ProposalNotFound(ProposalError):
    pass


class TransitionRefused(ProposalError):
    pass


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
    _migrate(con)
    con.executescript(_ONE_LIVE_PROPOSAL)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """Upgrade a store created by an older version. Safe to run on every connect."""
    _migrate_unique_index(con)
    _migrate_run_id(con)


def _migrate_run_id(con: sqlite3.Connection) -> None:
    """Add `run_id` (ticket #21) to a store created before it. Old rows keep NULL."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(proposals)")}
    if "run_id" not in cols:
        with con:
            con.execute("ALTER TABLE proposals ADD COLUMN run_id TEXT")


def _migrate_unique_index(con: sqlite3.Connection) -> None:
    """Upgrade a store created before the partial unique index (ticket #14's table).

    That table had a table-level UNIQUE, which also blocked re-proposing an
    expired or failed proposal. SQLite can't drop a table constraint, so the
    table is rebuilt once, inside a transaction. IDs are kept, so audit rows
    still point at the right proposals.
    """
    old = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'index' "
                      "AND name = 'sqlite_autoindex_proposals_1'").fetchone()
    if not old:
        return
    cols = ", ".join(r[1] for r in con.execute("PRAGMA table_info(proposals)"))
    new_table = SCHEMA.split("CREATE TABLE IF NOT EXISTS proposals", 1)[1].split(";", 1)[0]
    with con:
        con.execute(f"CREATE TABLE proposals_v2 {new_table}")
        con.execute(f"INSERT INTO proposals_v2 ({cols}) SELECT {cols} FROM proposals")
        con.execute("DROP TABLE proposals")
        con.execute("ALTER TABLE proposals_v2 RENAME TO proposals")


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

    run_id = (triage_result.get("run") or {}).get("run_id")
    return _store_items(triage_result.get("items") or [], source=status, actor=TRIAGE_ACTOR,
                        note=f"proposed from triage ({status})", store=store, now=now,
                        run_id=run_id)


def _store_items(items: list, *, source: str, actor: str, note: str,
                 store: str | Path | None, now: datetime | None,
                 run_id: str | None = None) -> dict:
    """Validate and insert items as pending proposals, one transaction, idempotently."""
    out: dict[str, list] = {"created": [], "already_proposed": [], "skipped": []}
    created_at = (now or datetime.now()).isoformat(timespec="seconds")
    with closing(connect_store(store)) as con, con:  # one transaction for the batch
        for item in items:
            problem = _skip_reason(item)
            if problem:
                order_id = item.get("order_id") if isinstance(item, dict) else None
                out["skipped"].append({"order_id": order_id, "problem": problem})
                continue
            audience, message = render_message(item)
            cur = con.execute(
                """INSERT INTO proposals (order_id, customer_id, amount_inr, failure_reason,
                       failed_at, recovery, audience, message, rationale, triage_status,
                       created_at, run_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT DO NOTHING""",
                (item["order_id"], item.get("customer_id"), item.get("amount_inr"),
                 item["failure_reason"], item["last_attempt_at"], item["recovery"],
                 audience, message, item.get("rationale"), source, created_at, run_id))
            if cur.rowcount == 1:
                row = _get(con, cur.lastrowid)
                _audit(con, row["id"], None, "pending", actor, created_at, note)
                out["created"].append(row)
            else:  # the live proposal that blocked the insert
                row = con.execute(
                    f"""SELECT * FROM proposals WHERE order_id = ? AND recovery = ?
                        AND failed_at = ? AND status NOT IN
                        ({", ".join("?" * len(RETRYABLE_STATUSES))})""",
                    (item["order_id"], item["recovery"], item["last_attempt_at"],
                     *RETRYABLE_STATUSES)).fetchone()
                out["already_proposed"].append(dict(row))
    return out


class NotProposable(ProposalError):
    """The order exists but has nothing to recover. The message is safe to show."""


def propose_recovery(order_id: str, *, db_path=None, store: str | Path | None = None,
                     now: datetime | None = None) -> dict | None:
    """Propose the playbook recovery for one order (the propose_recovery tool).

    The caller only names the order. Facts come from the read-only tools, the
    action from PLAYBOOK, the message from MESSAGE_TEMPLATES, so a model or an
    MCP client cannot choose what is sent or to whom. Idempotent: the same
    failure is proposed once. The result is always `pending`; nothing here can
    approve or send. Returns None if the order doesn't exist; raises
    NotProposable if its latest payment attempt did not fail.
    """
    order = tools.get_order(order_id, db_path=db_path)
    if order is None:
        return None
    last = order["payments"][-1] if order["payments"] else None
    if last is None or last["status"] != "FAILED":
        state = "has no payment attempts" if last is None else "was paid" \
            if last["status"] == "SUCCESS" else "has no failed payment"
        raise NotProposable(f"Order {order['order_id']} {state}, so there is nothing to recover.")
    reason = last["failure_reason"] or "UNKNOWN"
    item = {"order_id": order["order_id"], "customer_id": order["customer_id"],
            "amount_inr": order["amount_inr"], "failure_reason": reason,
            "last_attempt_at": last["attempted_at"],
            "recovery": PLAYBOOK.get(reason, "flag_for_human"), "rationale": TOOL_RATIONALE}
    # If a traced agent run made this call, remember which one (None from MCP clients).
    out = _store_items([item], source=TOOL_SOURCE, actor=TOOL_ACTOR,
                       note="proposed through the propose_recovery tool", store=store, now=now,
                       run_id=tracing.current_run_id())
    if out["skipped"]:  # can't happen with playbook-built items; never pass it through silently
        raise NotProposable(f"Order {order['order_id']} could not be proposed: "
                            f"{out['skipped'][0]['problem']}.")
    created = bool(out["created"])
    p = (out["created"] or out["already_proposed"])[0]
    return {"proposal_id": p["id"], "created": created, "status": p["status"],
            "order_id": p["order_id"], "amount_inr": p["amount_inr"],
            "failure_reason": p["failure_reason"], "recovery": p["recovery"],
            "audience": p["audience"], "message": p["message"],
            "next_step": "A person must approve this in the ops CLI before anything is sent."
                         if p["status"] == "pending" else
                         f"This failure already has a proposal that is {p['status']}."}


def pending_actions(*, limit: int = 20, store: str | Path | None = None) -> dict:
    """Pending proposals for the list_pending_actions tool. No contact details exist here."""
    keep = ("id", "order_id", "amount_inr", "failure_reason", "recovery", "audience",
            "message", "created_at")
    pending = list_proposals(store=store, status="pending")
    return {"total": len(pending), "limit": limit,
            "items": [{k: p[k] for k in keep} for p in pending[:limit]]}


def _audit(con: sqlite3.Connection, proposal_id: int, from_status: str | None,
           to_status: str, actor: str, at: str, note: str | None) -> None:
    con.execute("INSERT INTO audit_log (proposal_id, from_status, to_status, actor, at, note) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (proposal_id, from_status, to_status, actor, at, note))


def _get(con: sqlite3.Connection, proposal_id: int) -> dict:
    row = con.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
    if row is None:
        raise ProposalNotFound(f"proposal {proposal_id} does not exist")
    return dict(row)


def transition(con: sqlite3.Connection, proposal_id: int, from_status: str, to_status: str,
               *, actor: str, now: datetime, note: str | None = None) -> dict:
    """The only way a proposal's status changes. Call inside a transaction (`with con:`).

    Refuses moves not in TRANSITIONS. The UPDATE only matches if the status is
    still `from_status` (compare-and-set), so if someone else changed it first,
    this raises instead of overwriting their decision. Writes one audit row.
    """
    if (from_status, to_status) not in TRANSITIONS:
        raise TransitionRefused(f"a {from_status} proposal can't become {to_status}")
    if not actor or not actor.strip():
        raise TransitionRefused("every status change needs an actor")
    cur = con.execute("UPDATE proposals SET status = ? WHERE id = ? AND status = ?",
                      (to_status, proposal_id, from_status))
    if cur.rowcount != 1:
        current = _get(con, proposal_id)["status"]  # raises ProposalNotFound if missing
        raise TransitionRefused(f"proposal {proposal_id} is {current}, not {from_status}")
    _audit(con, proposal_id, from_status, to_status, actor.strip(),
           now.isoformat(timespec="seconds"), note)
    return _get(con, proposal_id)


def _expiry_reason(proposal: dict, now: datetime, *, db_path=None,
                   max_age: timedelta = MAX_PROPOSAL_AGE) -> str | None:
    """Why a proposal can no longer be approved, or None if its facts still hold.

    Reads the merchant DB through the read-only tools. A DB error propagates:
    if we can't check, we don't approve, and we don't expire either.
    """
    age = now - datetime.fromisoformat(proposal["created_at"])
    if age > max_age:
        return (f"proposal is {age.days} day(s) old (limit {max_age.days}); "
                "the next triage run will propose again if still needed")
    order = tools.get_order(proposal["order_id"], db_path=db_path)
    if order is None or not order["payments"]:
        return "order no longer found in the merchant data"
    last = order["payments"][-1]
    if last["status"] != "FAILED":
        return "the customer has paid since this was proposed"
    if last["attempted_at"] != proposal["failed_at"]:
        return "the order failed again since this was proposed; a newer proposal replaces it"
    return None


def approve(proposal_id: int, *, approver: str, note: str | None = None,
            store: str | Path | None = None, db_path=None, now: datetime | None = None,
            max_age: timedelta = MAX_PROPOSAL_AGE) -> dict:
    """Approve one pending proposal, after re-checking its facts.

    Returns the updated proposal. If its facts no longer hold, it is moved to
    `expired` instead and returned with an `expired_reason` key; the caller
    must show that reason. There is deliberately no "approve all": each
    message is approved by a person looking at it (ticket #17 keeps approval
    out of reach of the model and MCP clients).
    """
    now = now or datetime.now()
    with closing(connect_store(store)) as con:
        proposal = _get(con, proposal_id)
        if proposal["status"] != "pending":
            raise TransitionRefused(f"proposal {proposal_id} is {proposal['status']}; "
                                    "only pending proposals can be approved")
        reason = _expiry_reason(proposal, now, db_path=db_path, max_age=max_age)
        with con:
            if reason:
                expired = transition(con, proposal_id, "pending", "expired",
                                     actor=approver, now=now, note=reason)
                return {**expired, "expired_reason": reason}
            return transition(con, proposal_id, "pending", "approved",
                              actor=approver, now=now, note=note)


def reject(proposal_id: int, *, approver: str, reason: str,
           store: str | Path | None = None, now: datetime | None = None) -> dict:
    """Reject one pending proposal. A reason is required, for the audit log."""
    if not reason or not reason.strip():
        raise TransitionRefused("a rejection needs a reason")
    with closing(connect_store(store)) as con, con:
        return transition(con, proposal_id, "pending", "rejected", actor=approver,
                          now=now or datetime.now(), note=reason.strip())


def audit_log(*, store: str | Path | None = None,
              proposal_id: int | None = None) -> list[dict]:
    """Audit rows, oldest first, optionally for one proposal."""
    with closing(connect_store(store)) as con:
        if proposal_id is None:
            rows = con.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
        else:
            rows = con.execute("SELECT * FROM audit_log WHERE proposal_id = ? ORDER BY id",
                               (proposal_id,)).fetchall()
    return [dict(r) for r in rows]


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
    """CLI: propose, list, approve, reject, log (see the module docstring)."""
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
    lst = sub.add_parser("list", help="Show proposals with the exact message that would go out.")
    lst.add_argument("--status", choices=STATUSES, default="pending")
    apr = sub.add_parser("approve", help="Approve one pending proposal (re-checks the order).")
    apr.add_argument("id", type=int)
    apr.add_argument("--by", required=True, help="Your name, for the audit log.")
    apr.add_argument("--note")
    rej = sub.add_parser("reject", help="Reject one pending proposal.")
    rej.add_argument("id", type=int)
    rej.add_argument("--by", required=True, help="Your name, for the audit log.")
    rej.add_argument("--reason", required=True)
    snd = sub.add_parser("send", help="Send approved proposals to the outbox, once each.")
    snd.add_argument("--dry-run", action="store_true",
                     help="Show what would be sent, expired or failed; change nothing.")
    snd.add_argument("--retry-stuck", action="store_true",
                     help="Resend proposals stuck in 'sending' (same idempotency key).")
    log = sub.add_parser("log", help="Show the audit log.")
    log.add_argument("--id", type=int, help="Only this proposal.")
    args = parser.parse_args(argv)

    if args.command != "propose":
        return _review_command(args)

    if not 1 <= args.since_days <= 365:
        parser.error("--since-days must be between 1 and 365")
    if not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50")

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")

    # One trace for the whole command: the triage run, then storing its proposals.
    tracer = tracing.Tracer()
    with tracer.run("propose", since_days=args.since_days, limit=args.limit) as span:
        triage = triage_failed_payments(LLMClient(), since_days=args.since_days,
                                        limit=args.limit)
        result = propose_from_triage(triage)
        span.set(created=len(result["created"]),
                 already_proposed=len(result["already_proposed"]),
                 skipped=len(result["skipped"]))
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
    print(f"Trace: python -m merchant_ops.traces show {triage['run']['run_id']} "
          f"(file: {tracer.path})", file=sys.stderr)
    if triage["status"] == "error":
        return 2 if triage["run"]["stop_reason"] == "llm_unavailable" else 1
    return 0


def _review_command(args) -> int:
    """list / approve / reject / send / log. JSON to stdout, a plain line to stderr."""
    import json
    import sys

    def show(obj) -> None:
        print(json.dumps(obj, indent=2, ensure_ascii=False))

    import logging
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.command == "send":
            from merchant_ops.sending import OutboxSender, send_approved
            sender = OutboxSender()
            result = send_approved(sender=sender, dry_run=args.dry_run,
                                   retry_stuck=args.retry_stuck)
            show(result)
            counts = ", ".join(f"{len(v)} {k.replace('_', ' ')}" for k, v in result.items())
            where = "nothing was sent" if args.dry_run else f"outbox: {sender.path}"
            print(f"{counts} ({where}).", file=sys.stderr)
            return 1 if result.get("failed") or result.get("stuck") else 0
        if args.command == "list":
            show(list_proposals(status=args.status))
        elif args.command == "log":
            show(audit_log(proposal_id=args.id))
        elif args.command == "reject":
            p = reject(args.id, approver=args.by, reason=args.reason)
            print(f"Proposal {p['id']} rejected.", file=sys.stderr)
            show(p)
        else:  # approve
            p = approve(args.id, approver=args.by, note=args.note)
            show(p)
            if "expired_reason" in p:
                print(f"Proposal {p['id']} was NOT approved and is now expired: "
                      f"{p['expired_reason']}.", file=sys.stderr)
                return 1
            print(f"Proposal {p['id']} approved. Nothing was sent yet.", file=sys.stderr)
    except ProposalError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except sqlite3.Error:
        logging.getLogger(__name__).exception("store or merchant DB error")
        print("Error: the data is unavailable right now. Nothing was changed by the "
              "failing step; try again in a few minutes.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
