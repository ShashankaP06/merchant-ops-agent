"""Ticket #11: the model (and the agent trace) never see raw customer emails or phones.

Policy: docs/privacy.md. The filter lives in agent_tools.model_view, which every
tool result goes through; agent traces are scrubbed again with redact().
"""
import json
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from merchant_ops import agent_tools, tools
from merchant_ops.agent import run_agent
from merchant_ops.agent_tools import TOOL_SCHEMAS, model_view, redact, run_tool
from merchant_ops.seed_db import seed

from fakes import FakeLLM, answer, calls, tool_call

NOW = datetime(2026, 12, 1, 12, 0, 0)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


@pytest.fixture(scope="module")
def all_contacts(db):
    """Every raw email and phone in the DB, exactly as stored and lower-cased."""
    with closing(sqlite3.connect(db)) as con:
        rows = con.execute("SELECT email, phone FROM customers").fetchall()
    values = {v for row in rows for v in row if v}
    return values | {v.lower() for v in values}


@pytest.fixture(scope="module")
def customer_with_dupes(db):
    """A customer that has an email, a phone and a duplicate record: the worst case."""
    with closing(sqlite3.connect(db)) as con:
        ids = [r[0] for r in con.execute("SELECT id FROM customers ORDER BY id")]
    for cid in ids:
        full = tools.get_customer(cid, db_path=db)
        if full["emails"] and full["phone"] and full["duplicate_record_ids"]:
            return full
    pytest.fail("seed data should contain a duplicated customer with email and phone")


def assert_no_contacts(text, contacts):
    leaked = sorted(c for c in contacts if c in text)
    assert not leaked, f"personal data leaked: {leaked}"
    assert "@" not in text


# ---- the policy on get_customer ----

def test_customer_view_keeps_only_flags(db, customer_with_dupes, all_contacts):
    full = customer_with_dupes
    raw = run_tool("get_customer", json.dumps({"customer_id": full["customer_id"]}),
                   db_path=db, now=NOW)
    assert_no_contacts(raw, all_contacts)
    assert json.loads(raw) == {
        "customer_id": full["customer_id"],
        "name": full["name"],
        "duplicate_record_ids": full["duplicate_record_ids"],
        "has_email": True,
        "email_count": len(full["emails"]),
        "has_phone": True,
    }


def test_customer_without_contacts():
    out = model_view("get_customer", {"customer_id": 3, "name": "A", "emails": [],
                                      "phone": None, "duplicate_record_ids": []})
    assert out["has_email"] is False and out["email_count"] == 0 and out["has_phone"] is False


def test_humans_still_get_the_full_record(db, customer_with_dupes):
    # tools.py (used by the MCP server and our own code) is deliberately unchanged.
    full = tools.get_customer(customer_with_dupes["customer_id"], db_path=db)
    assert full["emails"] and full["phone"]


def test_every_customer_is_clean(db, all_contacts):
    with closing(sqlite3.connect(db)) as con:
        ids = [r[0] for r in con.execute("SELECT id FROM customers")]
    for cid in ids:
        raw = run_tool("get_customer", json.dumps({"customer_id": cid}), db_path=db, now=NOW)
        assert_no_contacts(raw, all_contacts)


@pytest.mark.parametrize("name,args", [
    ("get_failed_payments", {"limit": 50}), ("get_order", {"order_id": "ORD-1001"}),
    ("summarize_failures", {}), ("propose_recovery", {"order_id": "ORD-1120"}),
    ("list_pending_actions", {}),
])
def test_other_tools_carry_no_contacts(db, all_contacts, name, args):
    # If a tool ever starts returning contact details, this fails and points at
    # _MODEL_VIEWS, the one place the filter has to be added.
    store = db.parent / "privacy-actions.db"
    run_tool("propose_recovery", json.dumps({"order_id": "ORD-1120"}),
             db_path=db, store=store, now=NOW)  # so the pending list is not empty
    raw = run_tool(name, json.dumps(args), db_path=db, store=store, now=NOW)
    assert "error" not in json.loads(raw)
    assert_no_contacts(raw, all_contacts)


def test_every_tool_is_covered_by_the_tests_above():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {"get_customer", "get_failed_payments", "get_order", "summarize_failures",
                     "propose_recovery", "list_pending_actions"}
    assert set(agent_tools._MODEL_VIEWS) <= names


def test_schema_does_not_promise_contact_details():
    desc = next(s["function"]["description"] for s in TOOL_SCHEMAS
                if s["function"]["name"] == "get_customer")
    assert "has_email" in desc and "all known emails" not in desc


# ---- the agent: what the model is sent, and what the trace keeps ----

def test_model_and_trace_never_see_contacts(db, customer_with_dupes, all_contacts):
    cid = customer_with_dupes["customer_id"]
    llm = FakeLLM(calls(tool_call("c", "get_customer", {"customer_id": cid})),
                  answer("The customer has an email and a phone on file."))
    out = run_agent("Can we contact customer?", llm, db_path=db, now=NOW)

    assert_no_contacts(json.dumps(llm.requests), all_contacts)    # sent to the provider
    assert_no_contacts(json.dumps(out["tool_calls"]), all_contacts)  # stored / logged
    assert json.loads(out["tool_calls"][0]["result"])["has_phone"] is True


def test_trace_scrubs_contacts_the_model_typed(db, all_contacts):
    # Defence in depth: personal data in free text (here, the model's own
    # arguments, echoed in the error) is masked in the trace too.
    llm = FakeLLM(calls(tool_call("x", "get_order", {"order_id": "ravi7@example.com +91 9876543210"})),
                  answer("Could not find it."))
    out = run_agent("Find the order", llm, db_path=db, now=NOW)
    t = out["tool_calls"][0]
    assert "ravi7@example.com" not in t["arguments"] + t["result"]
    assert "9876543210" not in t["arguments"] + t["result"]
    assert "[email]" in t["arguments"] and "[phone]" in t["arguments"]


# ---- redact(), a pure function ----

@pytest.mark.parametrize("raw", [
    "ravi7@example.com", "RAVI7@EXAMPLE.COM", "a@b.co", "first.last+tag@mail.co.in",
])
def test_redact_emails(raw):
    assert redact(f"mail {raw} now") == "mail [email] now"


@pytest.mark.parametrize("raw", [
    "+91 9876543210", "9876543210", "09876543210", "0091-98765-43210", "98765 43210",
    "+919876543210", "6123456789",
])
def test_redact_phones(raw):
    assert redact(f"call {raw} now") == "call [phone] now"


@pytest.mark.parametrize("safe", [
    "ORD-1001", "2026-12-01 12:00:00", "18463.48", "customer 22", "1234567890",
    "amount 98765.43", "", "no contact here",
])
def test_redact_leaves_other_text_alone(safe):
    assert redact(safe) == safe


@pytest.mark.parametrize("value", [None, 7, {"a": 1}])
def test_redact_passes_non_strings_through(value):
    assert redact(value) == value
