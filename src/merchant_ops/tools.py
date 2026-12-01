"""Read-only connector into the merchant's database.

Everything that leaves this module is normalised: one order-ID format, one
status vocabulary, amounts as floats, timestamps as datetimes. The agent (and
any MCP client) never sees the raw mess, which keeps prompts simple and evals
stable.
"""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from merchant_ops.seed_db import DEFAULT_DB


# ---- connection ----

def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open the merchant DB read-only.

    `mode=ro` makes writes impossible at the SQLite level, so even a buggy tool
    or a prompt-injected agent cannot change the customer's data. Least
    privilege is enforced by the connection, not by trusting the caller.
    """
    path = Path(db_path or os.environ.get("MERCHANT_DB") or DEFAULT_DB)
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


def normalize_amount(raw: str | None) -> float | None:
    """'₹1,299.00', '1299', '1299.5 INR' -> float. Unparseable -> None."""
    if raw is None:
        return None
    digits = re.sub(r"[^\d.]", "", str(raw))
    try:
        return float(digits)
    except ValueError:  # '' or '1.2.3'
        return None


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
