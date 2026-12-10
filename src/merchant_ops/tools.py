"""Read-only connector into the merchant's database.

Everything that leaves this module is normalised: one order-ID format, one
status vocabulary, amounts as floats, timestamps as datetimes. The agent (and
any MCP client) never sees the raw mess, which keeps prompts simple and evals
stable.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from merchant_ops.seed_db import resolve_db_path


# ---- connection ----

def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open the merchant DB read-only.

    `mode=ro` makes writes impossible at the SQLite level, so even a buggy tool
    or a prompt-injected agent cannot change the customer's data. Least
    privilege is enforced by the connection, not by trusting the caller.
    """
    path = resolve_db_path(db_path)
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


# ---- normalisers ----

_FAILED = {"failed", "declined"}
_SUCCESS = {"success", "captured"}


def normalize_status(raw: str | None) -> str:
    """Map messy statuses to FAILED / SUCCESS / UNKNOWN."""
    if raw is None:
        return "UNKNOWN"
    s = raw.strip().lower()
    if s in _FAILED:
        return "FAILED"
    if s in _SUCCESS:
        return "SUCCESS"
    return "UNKNOWN"


_REASONS = {
    "insufficient_funds": "INSUFFICIENT_FUNDS",
    "bank_timeout": "BANK_TIMEOUT",
    "card_expired": "CARD_EXPIRED",
    "upi_pin_incorrect": "UPI_PIN_INCORRECT",
}


def normalize_reason(raw: str | None) -> str:
    """Map failure reasons to a fixed vocabulary; None -> UNKNOWN, anything new -> OTHER."""
    if raw is None or not raw.strip():
        return "UNKNOWN"
    key = re.sub(r"\s+", "_", raw.strip().lower())
    return _REASONS.get(key, "OTHER")


# Allow-list, not deny-list: describe the exact shape of a valid amount and
# reject everything else. Stripping "bad" characters instead lets stray ones
# (like the "." in "Rs.") silently change the number.
_CURRENCY = r"(?:₹|rs\.?|inr)"
_NUMBER = (
    r"(?:\d{1,2}(?:,\d{2})+,\d{3}"  # Indian grouping: 1,00,000 / 12,34,567
    r"|\d{1,3}(?:,\d{3})+"           # Western grouping: 1,299 / 100,000
    r"|\d+)"                         # no grouping: 1299
    r"(?:\.\d{1,2})?"                # optional paise: .5 / .50
)
_AMOUNT = re.compile(
    rf"\s*(?P<pre>{_CURRENCY})?\s*(?P<num>{_NUMBER})\s*(?P<post>{_CURRENCY})?\s*",
    flags=re.IGNORECASE | re.ASCII,
)


def normalize_amount(raw: str | None) -> float | None:
    """'₹1,299.00', 'Rs. 1,299', '1,00,000', '1299.5 INR' -> float.

    Anything not clearly a single non-negative INR amount ('1.2.3', '12 34',
    '-5', two numbers, two currency markers) -> None. A wrong number is worse
    than no number: callers already treat None as "unknown amount".
    """
    if raw is None:
        return None
    m = _AMOUNT.fullmatch(str(raw))
    if not m or (m["pre"] and m["post"]):
        return None
    return float(m["num"].replace(",", ""))


_DATE_FORMATS = ("%d/%m/%Y %H:%M",)


def normalize_datetime(raw: str | None) -> datetime | None:
    """Parse ISO, 'DD/MM/YYYY HH:MM' or epoch seconds. Unparseable -> None."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s.isdigit():
        return datetime.fromtimestamp(int(s))
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def normalize_order_id(raw: str) -> str:
    """'ord_1001', 'ORD-1001', ' Ord-1001 ' -> 'ORD-1001'."""
    m = re.fullmatch(r"\s*ord[-_](\d+)\s*", raw, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognised order id: {raw!r}")
    return f"ORD-{m.group(1)}"


# ---- connector tools ----
#
# Dates in the DB are free text in three formats, so time filtering and sorting
# happen in Python after normalising. Fine for a merchant this size; see the
# PR notes for how this would change at 10M rows.

MAX_PAGE = 50

# Product decision (ticket #12, GitHub issue #20): the longest look-back window any
# caller may ask for. One year covers "this month vs last year" questions, which is
# what support triage needs. Anything older is an analytics question for the
# warehouse, and an open-ended window would make summarize_failures scan everything.
# Both the agent (agent_tools.TOOL_SCHEMAS) and the MCP server read this constant.
MAX_SINCE_DAYS = 365


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat(timespec="seconds") if dt else None


def _payment(row: sqlite3.Row) -> dict:
    return {
        "payment_id": row["id"],
        "status": normalize_status(row["status"]),
        "failure_reason": normalize_reason(row["failure_reason"])
        if normalize_status(row["status"]) == "FAILED" else None,
        "attempted_at": normalize_datetime(row["attempted_at"]),
    }


def _payments_by_order(con: sqlite3.Connection, order_ids: list[str] | None = None) -> dict:
    """Raw order id -> payments in chronological order (ties broken by insert id)."""
    if order_ids is None:
        rows = con.execute("SELECT * FROM payments").fetchall()
    else:
        marks = ",".join("?" * len(order_ids))
        rows = con.execute(f"SELECT * FROM payments WHERE order_id IN ({marks})",
                           order_ids).fetchall()
    grouped: dict[str, list[dict]] = {}
    for r in rows:
        grouped.setdefault(r["order_id"], []).append(_payment(r))
    for attempts in grouped.values():
        attempts.sort(key=lambda p: (p["attempted_at"] or datetime.min, p["payment_id"]))
    return grouped


def get_failed_payments(since_days: int = 30, limit: int = 20, offset: int = 0,
                        now: datetime | None = None, db_path=None) -> dict:
    """Orders whose LATEST payment attempt failed within the window, newest first."""
    now = now or datetime.now()
    cutoff = now - timedelta(days=since_days)
    limit = max(1, min(int(limit), MAX_PAGE))  # hard cap: never dump the whole table
    offset = max(0, int(offset))

    with closing(connect(db_path)) as con:
        orders = {r["id"]: r for r in con.execute("SELECT * FROM orders")}
        payments = _payments_by_order(con)

    failed = []
    for raw_id, attempts in payments.items():
        last = attempts[-1]
        if last["status"] != "FAILED":
            continue  # a later retry succeeded: not lost revenue
        if last["attempted_at"] is None or last["attempted_at"] < cutoff:
            continue
        order = orders.get(raw_id)
        failed.append({
            "order_id": normalize_order_id(raw_id),
            "customer_id": order["customer_id"] if order else None,
            "amount_inr": normalize_amount(order["amount"]) if order else None,
            "failure_reason": last["failure_reason"],
            "attempts": len(attempts),
            "last_attempt_at": last["attempted_at"],
        })

    failed.sort(key=lambda it: it["last_attempt_at"], reverse=True)
    page = failed[offset:offset + limit]
    for it in page:
        it["last_attempt_at"] = _iso(it["last_attempt_at"])
    return {"total": len(failed), "limit": limit, "offset": offset, "items": page}


def get_order(order_id: str, db_path=None) -> dict | None:
    """One order plus its full payment history. Accepts 'ORD-1001' or 'ord_1001'."""
    canonical = normalize_order_id(order_id)
    digits = canonical.split("-", 1)[1]
    raw_ids = [f"ORD-{digits}", f"ord_{digits}"]  # the DB still stores both formats

    with closing(connect(db_path)) as con:
        marks = ",".join("?" * len(raw_ids))
        row = con.execute(f"SELECT * FROM orders WHERE id IN ({marks})", raw_ids).fetchone()
        if row is None:
            return None
        attempts = _payments_by_order(con, raw_ids).get(row["id"], [])

    return {
        "order_id": canonical,
        "customer_id": row["customer_id"],
        "amount_inr": normalize_amount(row["amount"]),
        "created_at": _iso(normalize_datetime(row["created_at"])),
        "payments": [{**p, "attempted_at": _iso(p["attempted_at"])} for p in attempts],
    }


def _phone_key(raw: str | None) -> str | None:
    """'+91 98765 43210', '09876543210', '9876543210' -> '9876543210'."""
    digits = re.sub(r"\D", "", raw or "")
    return digits[-10:] or None


def get_customer(customer_id: int, db_path=None) -> dict | None:
    """Customer profile with duplicate records (same name ignoring case + same phone) merged."""
    with closing(connect(db_path)) as con:
        me = con.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if me is None:
            return None
        same_name = con.execute("SELECT * FROM customers WHERE lower(trim(name)) = lower(trim(?))",
                                (me["name"],)).fetchall()

    group = sorted((r for r in same_name if _phone_key(r["phone"]) == _phone_key(me["phone"])),
                   key=lambda r: r["id"])
    primary = group[0]  # lowest id = oldest record is the canonical one
    return {
        "customer_id": primary["id"],
        "name": primary["name"],
        "emails": sorted({r["email"].strip().lower() for r in group if r["email"]}),
        "phone": primary["phone"],
        "duplicate_record_ids": [r["id"] for r in group if r["id"] != primary["id"]],
    }


def summarize_failures(since_days: int = 30, now: datetime | None = None, db_path=None) -> dict:
    """Failed-order count and INR value per reason, across ALL pages."""
    now = now or datetime.now()
    by_reason: dict[str, dict] = {}
    offset, total = 0, None
    while total is None or offset < total:
        page = get_failed_payments(since_days=since_days, limit=MAX_PAGE, offset=offset,
                                   now=now, db_path=db_path)
        total = page["total"]
        for it in page["items"]:
            bucket = by_reason.setdefault(it["failure_reason"], {"count": 0, "amount_inr": 0.0})
            bucket["count"] += 1
            bucket["amount_inr"] += it["amount_inr"] or 0.0
        if not page["items"]:
            break
        offset += len(page["items"])

    for bucket in by_reason.values():
        bucket["amount_inr"] = round(bucket["amount_inr"], 2)
    return {
        "since_days": since_days,
        "failed_orders": sum(b["count"] for b in by_reason.values()),
        "total_inr": round(sum(b["amount_inr"] for b in by_reason.values()), 2),
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1]["amount_inr"])),
    }
