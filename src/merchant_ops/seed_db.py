"""Seed a deliberately messy 'customer' database.

This simulates what an FDE finds inside a real merchant: duplicate customers,
amounts stored as free text, inconsistent status values, mixed date formats
and missing fields. The MCP tools must cope with all of it.

Run:  python -m merchant_ops.seed_db  (writes $MERCHANT_DB, else data/merchant.db)
"""

from __future__ import annotations

import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "merchant.db"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """The single answer to "where is the merchant DB?".

    Order: explicit argument, then the MERCHANT_DB env var, then DEFAULT_DB.
    Both the seeder and the read-only tools call this, so they can never
    disagree. It runs at call time (not import time), so env changes apply.
    """
    return Path(db_path or os.environ.get("MERCHANT_DB") or DEFAULT_DB)

SCHEMA = """
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS payments;

CREATE TABLE customers (
    id          INTEGER PRIMARY KEY,
    name        TEXT,
    email       TEXT,          -- sometimes NULL, sometimes mixed case
    phone       TEXT           -- '+91 98...', '98...', '0098...'
);

CREATE TABLE orders (
    id          TEXT PRIMARY KEY,   -- 'ORD-1001' or 'ord_1001' (two legacy systems)
    customer_id INTEGER,
    amount      TEXT,               -- '₹1,299.00', '1299', '1299.5 INR'
    created_at  TEXT                -- ISO, 'DD/MM/YYYY HH:MM', or epoch seconds
);

CREATE TABLE payments (
    id             INTEGER PRIMARY KEY,
    order_id       TEXT,
    status         TEXT,            -- 'FAILED', 'failed', 'Failed ', 'declined', 'success', 'SUCCESS'
    failure_reason TEXT,            -- 'INSUFFICIENT_FUNDS', 'insufficient funds', 'bank_timeout', NULL
    attempted_at   TEXT
);
"""

FIRST = ["Asha", "Ravi", "Priya", "Kiran", "Meera", "Arjun", "Divya", "Rahul", "Sneha", "Vikram"]
LAST = ["Rao", "Sharma", "Iyer", "Patel", "Reddy", "Nair", "Gupta", "Shetty"]
REASONS = [
    "INSUFFICIENT_FUNDS", "insufficient funds", "Insufficient Funds",
    "bank_timeout", "BANK_TIMEOUT", "card_expired", "UPI_PIN_INCORRECT",
    "upi pin incorrect", None,
]
FAILED = ["FAILED", "failed", "Failed ", "declined", "DECLINED"]
SUCCESS = ["success", "SUCCESS", "captured"]


def _messy_amount(rng: random.Random, value: float) -> str:
    style = rng.randint(0, 2)
    if style == 0:
        # Split the "symbol" style between ₹ and "Rs." without another rng call,
        # so the rest of the seeded data (and every total) stays identical.
        prefix = "Rs. " if int(value) % 2 else "₹"
        return f"{prefix}{value:,.2f}"
    if style == 1:
        return str(int(value)) if value == int(value) else str(value)
    return f"{value} INR"


def _messy_date(rng: random.Random, dt: datetime) -> str:
    style = rng.randint(0, 2)
    if style == 0:
        return dt.isoformat(timespec="seconds")
    if style == 1:
        return dt.strftime("%d/%m/%Y %H:%M")
    return str(int(dt.timestamp()))


def seed(db_path: str | Path | None = None, n_customers: int = 40, seed_value: int = 42,
         now: datetime | None = None) -> Path:
    db_path = resolve_db_path(db_path)
    rng = random.Random(seed_value)
    now = now or datetime.now().replace(microsecond=0)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)

    customers = []
    for cid in range(1, n_customers + 1):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        email = None if rng.random() < 0.15 else f"{name.split()[0].lower()}{cid}@example.com"
        phone = rng.choice(["+91 ", "", "0"]) + f"9{rng.randint(100000000, 999999999)}"
        customers.append((cid, name, email, phone))

    # Duplicate customers: same person, different casing / missing email (classic CRM mess)
    for dup_id, src in zip(range(n_customers + 1, n_customers + 6), customers[:5]):
        _, name, email, phone = src
        customers.append((dup_id, name.upper(), email.upper() if email else None, phone))

    con.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

    pay_id = 1
    for i in range(1, 121):
        oid = f"ORD-{1000 + i}" if rng.random() < 0.7 else f"ord_{1000 + i}"
        cust = rng.choice(customers)[0]
        value = rng.choice([299, 499, 1299, 2499, 4999, 1299.5, 89.99])
        created = now - timedelta(days=rng.randint(0, 60), hours=rng.randint(0, 23))
        con.execute("INSERT INTO orders VALUES (?,?,?,?)",
                    (oid, cust, _messy_amount(rng, value), _messy_date(rng, created)))

        # 1-3 payment attempts; ~35% of orders end failed
        attempts = rng.randint(1, 3)
        ends_failed = rng.random() < 0.35
        for a in range(attempts):
            last = a == attempts - 1
            failed = (not last) or ends_failed
            status = rng.choice(FAILED) if failed else rng.choice(SUCCESS)
            reason = rng.choice(REASONS) if failed else None
            at = created + timedelta(minutes=5 * (a + 1))
            con.execute("INSERT INTO payments VALUES (?,?,?,?,?)",
                        (pay_id, oid, status, reason, _messy_date(rng, at)))
            pay_id += 1

    con.commit()
    con.close()
    return db_path


if __name__ == "__main__":
    print(f"Seeded {seed()}")
