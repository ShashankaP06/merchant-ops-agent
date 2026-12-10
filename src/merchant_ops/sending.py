"""Send approved proposals: the only code that reaches a customer.

Only `approved` proposals are sent (`actions.approve` is the human gate). For
each one, `send_approved`:

1. Re-checks the order through the read-only tools. If the customer paid, the
   order failed again or the proposal is stale, it becomes `expired`.
2. Looks up the contact detail with `tools.get_customer`. This is code, at the
   last moment: the model never saw an email or phone (see docs/privacy.md).
   No contact details means `failed`, with the reason, not a crash.
3. Moves the proposal to `sending` (compare-and-set, committed) **before**
   calling the sender, then to `sent` or `failed` after.
4. Passes a stable idempotency key to the sender.

Why that order: "exactly once" can't be guaranteed across two systems. If we
sent first and crashed before recording it, a re-run would send again. By
marking `sending` first, a crash leaves the proposal visibly stuck in
`sending` instead of silently sendable twice. A stuck proposal is only sent
again when asked (`retry_stuck=True`), with the *same* idempotency key, so a
provider that honours keys (like `OutboxSender`, and real email/SMS APIs)
drops the duplicate. At-least-once delivery plus idempotency keys gives
effectively-once.

The compare-and-set also makes two `send` runs at the same time safe: only one
of them can move a proposal from `approved` to `sending`.

Contact details appear in full only in what the sender delivers. Results,
audit notes and logs carry a masked form.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Protocol

from merchant_ops import tools
from merchant_ops.actions import (PAYMENT_LINK, TransitionRefused, _expiry_reason,
                                  connect_store, transition)
from merchant_ops.agent_tools import redact

logger = logging.getLogger(__name__)

DEFAULT_OUTBOX = Path(__file__).resolve().parents[2] / "data" / "outbox.jsonl"
DEFAULT_TEAM_CHANNEL = "ops-team"
DEFAULT_PAYMENT_LINK_BASE = "https://pay.example.com/orders/"


class Sender(Protocol):
    """Anything that can deliver a message. Real email/SMS providers fit this shape."""

    name: str

    def send(self, *, channel: str, to: str, message: str,
             idempotency_key: str) -> dict:
        """Deliver once per idempotency_key. Returns {"provider_id", "duplicate"}.

        Raises on failure. A key seen before must not be delivered again;
        return the earlier provider_id with duplicate=True instead.
        """
        ...


class OutboxSender:
    """Appends one JSON line per message to a local file, honouring idempotency keys.

    Stands in for an email/SMS provider in demos: `data/outbox.jsonl`, or
    $OUTBOX_PATH.
    """

    name = "outbox"

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.environ.get("OUTBOX_PATH") or DEFAULT_OUTBOX)

    def _sent_keys(self) -> set[str]:
        if not self.path.exists():
            return set()
        with self.path.open(encoding="utf-8") as f:
            return {json.loads(line)["idempotency_key"] for line in f if line.strip()}

    def send(self, *, channel: str, to: str, message: str, idempotency_key: str) -> dict:
        provider_id = f"outbox:{idempotency_key}"
        if idempotency_key in self._sent_keys():
            return {"provider_id": provider_id, "duplicate": True}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"idempotency_key": idempotency_key, "channel": channel,
                                "to": to, "message": message}, ensure_ascii=False) + "\n")
        return {"provider_id": provider_id, "duplicate": False}


class NoContact(Exception):
    """The customer can't be reached. The message is safe to show."""


def mask(channel: str, to: str) -> str:
    """A recognisable but non-identifying form of a contact detail."""
    if channel == "email" and "@" in to:
        local, domain = to.split("@", 1)
        return f"{local[:1]}***@{domain}"
    if channel == "sms":
        digits = "".join(c for c in to if c.isdigit())
        return f"******{digits[-4:]}"
    return to  # team channels are not personal data


def idempotency_key(proposal: dict) -> str:
    """Stable per proposal, so a retry of the same proposal can never be delivered twice.

    Per proposal (not per order): a *new* proposal for the same failure, after
    an earlier one failed, is a new decision by a person and must be sendable.
    """
    return f"merchant-ops:proposal:{proposal['id']}"


def recipient(proposal: dict, *, db_path=None) -> tuple[str, str]:
    """(channel, address) for a proposal. Team messages go to the team channel."""
    if proposal["audience"] == "team":
        return "team", os.environ.get("TEAM_CHANNEL") or DEFAULT_TEAM_CHANNEL
    if proposal["customer_id"] is None:
        raise NoContact("the order has no customer")
    customer = tools.get_customer(proposal["customer_id"], db_path=db_path)
    if customer is None:
        raise NoContact("customer not found in the merchant data")
    if customer["emails"]:
        return "email", customer["emails"][0]
    if customer["phone"]:
        return "sms", customer["phone"]
    raise NoContact("customer has no email or phone on file")


def final_message(proposal: dict) -> str:
    """The approved text, with the payment link filled in. Nothing else changes."""
    base = os.environ.get("PAYMENT_LINK_BASE") or DEFAULT_PAYMENT_LINK_BASE
    return proposal["message"].replace(PAYMENT_LINK, f"{base}{proposal['order_id']}")


def send_approved(*, sender: Sender, store: str | Path | None = None, db_path=None,
                  now: datetime | None = None, dry_run: bool = False,
                  retry_stuck: bool = False) -> dict:
    """Send every approved proposal once. See the module docstring for the guarantees.

    Returns lists of {"id", "order_id", ...} entries under: sent, expired,
    failed, stuck (in `sending` from an earlier run that didn't finish),
    skipped (another run got there first). With dry_run=True nothing changes
    and nothing is sent; entries go under would_send / would_expire /
    would_fail instead.
    """
    now = now or datetime.now()
    actor = f"sender:{sender.name}"
    out: dict[str, list] = {k: [] for k in (
        "sent", "expired", "failed", "stuck", "skipped",
        "would_send", "would_expire", "would_fail")}

    def entry(p: dict, **extra) -> dict:
        return {"id": p["id"], "order_id": p["order_id"], "recovery": p["recovery"], **extra}

    def move(con, p, src, dst, note) -> bool:
        try:
            with con:
                transition(con, p["id"], src, dst, actor=actor, now=now, note=note)
            return True
        except TransitionRefused:  # another run changed it first
            out["skipped"].append(entry(p, reason="already handled by another run"))
            return False

    with closing(connect_store(store)) as con:
        rows = [dict(r) for r in con.execute(
            "SELECT * FROM proposals WHERE status IN ('approved', 'sending') ORDER BY id")]
        for p in rows:
            if p["status"] == "sending" and not retry_stuck:
                out["stuck"].append(entry(p, reason="a previous send did not finish; "
                                                    "re-run with retry_stuck to resend "
                                                    "with the same idempotency key"))
                continue
            if p["status"] == "sending" and dry_run:
                out["would_send"].append(entry(p, retry=True))
                continue

            if p["status"] == "approved":
                reason = _expiry_reason(p, now, db_path=db_path)
                if reason:
                    if dry_run:
                        out["would_expire"].append(entry(p, reason=reason))
                    elif move(con, p, "approved", "expired", reason):
                        out["expired"].append(entry(p, reason=reason))
                    continue

            try:
                channel, to = recipient(p, db_path=db_path)
            except NoContact as exc:
                if dry_run:
                    out["would_fail"].append(entry(p, reason=str(exc)))
                elif move(con, p, p["status"], "failed", str(exc)):
                    out["failed"].append(entry(p, reason=str(exc)))
                continue

            masked = mask(channel, to)
            if dry_run:
                out["would_send"].append(entry(p, channel=channel, to=masked))
                continue
            if p["status"] == "approved" and not move(
                    con, p, "approved", "sending", f"sending by {channel} to {masked}"):
                continue

            try:
                result = sender.send(channel=channel, to=to, message=final_message(p),
                                     idempotency_key=idempotency_key(p))
            except Exception as exc:  # any provider error: record it, keep going
                logger.error("sender %s failed for proposal %s: %s: %s", sender.name,
                             p["id"], type(exc).__name__, redact(str(exc)))
                reason = f"sender error ({type(exc).__name__})"
                if move(con, p, "sending", "failed", reason):
                    out["failed"].append(entry(p, channel=channel, to=masked, reason=reason))
                continue

            dup = " (duplicate: already delivered)" if result.get("duplicate") else ""
            note = f"sent by {channel} to {masked}; provider id {result['provider_id']}{dup}"
            if move(con, p, "sending", "sent", note):
                out["sent"].append(entry(p, channel=channel, to=masked,
                                         duplicate=bool(result.get("duplicate"))))
    if not dry_run:
        out = {k: v for k, v in out.items() if not k.startswith("would_")}
    else:
        out = {k: v for k, v in out.items() if k.startswith("would_") or k == "stuck"}
    return out

