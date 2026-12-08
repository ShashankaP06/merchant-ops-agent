from contextlib import closing
from datetime import datetime

import pytest

from merchant_ops import tools
from merchant_ops.seed_db import seed

NOW = datetime(2026, 12, 1, 12, 0, 0)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


# ---- normalisers: the messy-data contract ----

@pytest.mark.parametrize("raw,expected", [
    ("FAILED", "FAILED"), ("Failed ", "FAILED"), ("declined", "FAILED"),
    ("SUCCESS", "SUCCESS"), ("captured", "SUCCESS"), (None, "UNKNOWN"), ("weird", "UNKNOWN"),
])
def test_normalize_status(raw, expected):
    assert tools.normalize_status(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    # formats the seed DB already writes
    ("₹1,299.00", 1299.0), ("1299", 1299.0), ("1299.5 INR", 1299.5),
    # issue #11: the "." in "Rs." must not become a decimal point
    ("Rs. 1,299", 1299.0), ("Rs.1299", 1299.0), ("Rs 1299", 1299.0), ("rs. 1,299.50", 1299.5),
    ("RS.1299", 1299.0), ("1299 Rs.", 1299.0), ("1299 rs", 1299.0),
    ("₹ 1299", 1299.0), ("1299₹", 1299.0), ("INR 1,299", 1299.0), ("inr1299.5", 1299.5),
    ("  1299  ", 1299.0), ("1299.", None), (".5", None), ("0.50", 0.5),
    # Indian and Western thousands grouping
    ("1,00,000", 100000.0), ("₹12,34,567.89", 1234567.89), ("100,000", 100000.0),
    ("1,000,000.00", 1000000.0),
    # not sure -> None (fail loudly, never guess)
    ("abc", None), (None, None), ("", None), ("   ", None), ("Rs.", None), ("INR", None),
    ("1.2.3", None), ("12 34", None), ("-1299", None), ("Rs. -1299", None),
    ("1299 and 500", None), ("Rs. 1299 INR", None), ("₹Rs. 1299", None),
    ("1,2,99", None), ("12,99", None), ("1299,00", None), (",1299", None), ("1,299,", None),
    ("1299.123", None), ("1299.5.0", None), ("$1299", None), ("1e3", None),
])
def test_normalize_amount(raw, expected):
    assert tools.normalize_amount(raw) == expected


def test_every_seeded_amount_parses(db):
    with closing(tools.connect(db)) as con:
        raw = [r["amount"] for r in con.execute("SELECT amount FROM orders")]
    assert any(a.startswith("Rs. ") for a in raw)  # the issue #11 format is exercised
    assert all(tools.normalize_amount(a) is not None for a in raw), raw


@pytest.mark.parametrize("raw,expected", [
    ("insufficient funds", "INSUFFICIENT_FUNDS"), ("Insufficient Funds", "INSUFFICIENT_FUNDS"),
    ("BANK_TIMEOUT", "BANK_TIMEOUT"), ("upi pin incorrect", "UPI_PIN_INCORRECT"),
    (None, "UNKNOWN"), ("something new", "OTHER"),
])
def test_normalize_reason(raw, expected):
    assert tools.normalize_reason(raw) == expected


def test_normalize_datetime_formats():
    assert tools.normalize_datetime("2026-11-30T10:15:00") == datetime(2026, 11, 30, 10, 15)
    assert tools.normalize_datetime("30/11/2026 10:15") == datetime(2026, 11, 30, 10, 15)
    assert tools.normalize_datetime(str(int(datetime(2026, 11, 30, 10, 15).timestamp()))) == \
        datetime(2026, 11, 30, 10, 15)
    assert tools.normalize_datetime("garbage") is None


def test_order_id_variants_resolve_to_same_order():
    assert tools.normalize_order_id("ord_1001") == tools.normalize_order_id("ORD-1001") == "ORD-1001"


# ---- tools ----

def test_failed_payments_are_clean_and_paginated(db):
    page = tools.get_failed_payments(since_days=60, limit=5, now=NOW, db_path=db)
    assert page["total"] > 5
    assert len(page["items"]) == 5
    for it in page["items"]:
        assert it["order_id"].startswith("ORD-")
        assert isinstance(it["amount_inr"], float)
        assert it["failure_reason"].isupper()
    times = [it["last_attempt_at"] for it in page["items"]]
    assert times == sorted(times, reverse=True)


def test_pagination_caps_limit(db):
    page = tools.get_failed_payments(since_days=60, limit=10_000, now=NOW, db_path=db)
    assert page["limit"] == tools.MAX_PAGE


def test_get_order_accepts_either_id_format(db):
    first = tools.get_failed_payments(since_days=60, limit=1, now=NOW, db_path=db)["items"][0]
    digits = first["order_id"].split("-")[1]
    a = tools.get_order(f"ORD-{digits}", db_path=db)
    b = tools.get_order(f"ord_{digits}", db_path=db)
    assert a == b and a["payments"][-1]["status"] == "FAILED"


def test_get_order_missing(db):
    assert tools.get_order("ORD-999999", db_path=db) is None


def test_customer_duplicates_are_merged(db):
    c = tools.get_customer(1, db_path=db)
    assert 41 in c["duplicate_record_ids"]  # seed creates 41 as a dup of 1
    assert c["emails"] == sorted({e.lower() for e in c["emails"]})


def test_summary_matches_failed_total(db):
    s = tools.summarize_failures(since_days=60, now=NOW, db_path=db)
    assert s["failed_orders"] == sum(v["count"] for v in s["by_reason"].values())


def test_connection_is_read_only(db):
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        with closing(tools.connect(db)) as con:
            con.execute("DELETE FROM orders")
