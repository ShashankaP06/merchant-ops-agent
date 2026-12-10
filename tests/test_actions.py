"""Proposals: triage suggestions stored once, as pending, in our own store. No network."""
import hashlib
import json
import sqlite3
from datetime import datetime

import pytest

from merchant_ops import actions
from merchant_ops.actions import (MESSAGE_TEMPLATES, PAYMENT_LINK, connect_store,
                                  list_proposals, propose_from_triage, render_message)
from merchant_ops.providers import AllProvidersFailed
from merchant_ops.seed_db import seed
from merchant_ops.triage import PLAYBOOK, RECOVERY_ACTIONS, triage_failed_payments
from fakes import FakeLLM, answer, calls, tool_call

NOW = datetime(2026, 12, 1, 12, 0, 0)
TOP3 = ["ORD-1120", "ORD-1010", "ORD-1074"]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


@pytest.fixture
def store(tmp_path):
    return tmp_path / "actions.db"


def triage(db, *, model_items=None, bad_json=False):
    fetch = calls(tool_call("f1", "get_failed_payments", {"since_days": 30, "limit": 3}))
    if bad_json:
        reply = answer("not json")
    else:
        items = model_items if model_items is not None else [
            {"order_id": "ORD-1120", "recovery": "send_reminder_later", "rationale": "Low balance."},
            {"order_id": "ORD-1010", "recovery": "retry_payment", "rationale": "Bank timed out."},
            {"order_id": "ORD-1074", "recovery": "send_new_payment_link", "rationale": "Wrong PIN."}]
        reply = answer(json.dumps({"summary": "3 failed orders.", "items": items}))
    return triage_failed_payments(FakeLLM(fetch, reply), limit=3, db_path=db, now=NOW)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- templates are data ----

def test_every_recovery_action_has_a_template():
    assert set(MESSAGE_TEMPLATES) == set(RECOVERY_ACTIONS)
    assert {aud for aud, _ in MESSAGE_TEMPLATES.values()} <= set(actions.AUDIENCES)
    assert MESSAGE_TEMPLATES["flag_for_human"][0] == "team"


@pytest.mark.parametrize("recovery", sorted(RECOVERY_ACTIONS))
def test_every_template_renders_with_tool_facts_only(recovery):
    item = {"order_id": "ORD-1", "customer_id": 7, "amount_inr": 1299.0,
            "failure_reason": "CARD_EXPIRED", "recovery": recovery}
    audience, text = render_message(item)
    assert "ORD-1" in text and "₹1,299.00" in text
    assert "{" not in text.replace(PAYMENT_LINK, "")  # no unfilled fields


def test_customer_messages_never_contain_the_models_rationale(db, store):
    out = propose_from_triage(triage(db), store=store, now=NOW)
    for p in out["created"]:
        assert p["rationale"] not in p["message"]


def test_missing_amount_still_renders():
    _, text = render_message({"order_id": "ORD-1", "amount_inr": None,
                              "failure_reason": "BANK_TIMEOUT", "recovery": "retry_payment"})
    assert "the amount due" in text


# ---- proposing ----

def test_triage_items_become_pending_proposals(db, store):
    out = propose_from_triage(triage(db), store=store, now=NOW)

    assert [p["order_id"] for p in out["created"]] == TOP3
    assert out["already_proposed"] == [] and out["skipped"] == []
    first = out["created"][0]
    assert first["status"] == "pending"
    assert first["recovery"] == "send_reminder_later" and first["audience"] == "customer"
    assert first["amount_inr"] == 499.0 and first["customer_id"] == 22
    assert first["failed_at"] == "2026-11-29T01:15:00"
    assert first["rationale"] == "Low balance."
    assert first["triage_status"] == "ok"
    assert first["created_at"] == "2026-12-01T12:00:00"
    assert "₹499.00" in first["message"] and PAYMENT_LINK in first["message"]
    assert len(list_proposals(store=store, status="pending")) == 3


def test_rerun_is_a_no_op(db, store):
    first = propose_from_triage(triage(db), store=store, now=NOW)
    later = datetime(2026, 12, 2, 9, 0, 0)  # even on another day
    again = propose_from_triage(triage(db), store=store, now=later)

    assert again["created"] == []
    assert [p["id"] for p in again["already_proposed"]] == [p["id"] for p in first["created"]]
    assert len(list_proposals(store=store)) == 3


def test_a_new_failed_attempt_gets_a_new_proposal(store):
    item = {"order_id": "ORD-1", "customer_id": 1, "amount_inr": 10.0,
            "failure_reason": "BANK_TIMEOUT", "last_attempt_at": "2026-11-01T10:00:00",
            "recovery": "retry_payment", "rationale": ""}
    result = {"status": "ok", "items": [item]}
    propose_from_triage(result, store=store, now=NOW)
    later = {"status": "ok", "items": [{**item, "last_attempt_at": "2026-11-05T10:00:00"}]}
    out = propose_from_triage(later, store=store, now=NOW)
    assert len(out["created"]) == 1
    assert len(list_proposals(store=store)) == 2


def test_duplicates_are_refused_by_the_database_not_just_python(db, store):
    propose_from_triage(triage(db), store=store, now=NOW)
    row = list_proposals(store=store)[0]
    with sqlite3.connect(store) as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO proposals (order_id, failure_reason, failed_at, recovery, "
                    "audience, message, triage_status, created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (row["order_id"], row["failure_reason"], row["failed_at"], row["recovery"],
                     "customer", "x", "ok", "now"))


def test_error_triage_creates_nothing(db, store):
    result = triage_failed_payments(FakeLLM(AllProvidersFailed("down")), db_path=db, now=NOW)
    assert result["status"] == "error"
    out = propose_from_triage(result, store=store, now=NOW)
    assert out["created"] == [] and out["already_proposed"] == []
    assert "nothing to propose" in out["skipped"][0]["problem"]
    assert list_proposals(store=store) == []


def test_fallback_triage_is_proposed_from_tool_facts_and_playbook(db, store):
    result = triage(db, bad_json=True)
    assert result["status"] == "fallback"
    out = propose_from_triage(result, store=store, now=NOW)
    assert [p["order_id"] for p in out["created"]] == TOP3
    for p in out["created"]:
        assert p["triage_status"] == "fallback"
        assert p["recovery"] == PLAYBOOK[p["failure_reason"]]


def test_items_that_break_the_playbook_are_skipped(store):
    good = {"order_id": "ORD-1", "failure_reason": "BANK_TIMEOUT",
            "last_attempt_at": "2026-11-01T10:00:00", "recovery": "retry_payment"}
    result = {"status": "ok", "items": [
        good,
        {**good, "order_id": "ORD-2", "recovery": "refund_everyone"},
        {**good, "order_id": "ORD-3", "recovery": "send_new_payment_link"},
        {**good, "order_id": "ORD-4", "last_attempt_at": None},
        "not an object",
    ]}
    out = propose_from_triage(result, store=store, now=NOW)
    assert [p["order_id"] for p in out["created"]] == ["ORD-1"]
    assert [s["order_id"] for s in out["skipped"]] == ["ORD-2", "ORD-3", "ORD-4", None]


def test_flag_for_human_goes_to_the_team(store):
    item = {"order_id": "ORD-9", "customer_id": 3, "amount_inr": 50.0, "failure_reason": "OTHER",
            "last_attempt_at": "2026-11-01T10:00:00", "recovery": "flag_for_human"}
    out = propose_from_triage({"status": "ok", "items": [item]}, store=store, now=NOW)
    p = out["created"][0]
    assert p["audience"] == "team" and "customer 3" in p["message"]


# ---- least privilege ----

def test_proposing_never_writes_the_merchant_db(db, store):
    before = sha(db)
    propose_from_triage(triage(db), store=store, now=NOW)
    assert sha(db) == before
    assert store.exists() and store != db


def test_the_store_refuses_to_be_the_merchant_db(db, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(db))
    with pytest.raises(ValueError, match="merchant DB"):
        connect_store(db)


def test_store_path_comes_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIONS_DB", str(tmp_path / "from_env.db"))
    connect_store().close()
    assert (tmp_path / "from_env.db").exists()


def test_proposals_store_no_contact_details(db, store):
    propose_from_triage(triage(db), store=store, now=NOW)
    with sqlite3.connect(store) as con:
        cols = {r[1] for r in con.execute("PRAGMA table_info(proposals)")}
        dump = "\n".join(con.iterdump())
    assert not cols & {"email", "phone", "name"}
    assert "@" not in dump


# ---- CLI ----

def test_cli_propose_twice(db, store, monkeypatch, capsys):
    monkeypatch.setenv("ACTIONS_DB", str(store))
    replies = [triage(db)]  # the same triage result both times

    monkeypatch.setattr("merchant_ops.triage.triage_failed_payments",
                        lambda client, since_days, limit: replies[0])
    monkeypatch.setattr("merchant_ops.providers.LLMClient", lambda: None)

    assert actions.main(["propose", "--limit", "3"]) == 0
    first = capsys.readouterr()
    assert [p["order_id"] for p in json.loads(first.out)["created"]] == TOP3
    assert "3 new proposal(s), 0 already proposed. Nothing was sent." in first.err

    assert actions.main(["propose", "--limit", "3"]) == 0
    second = capsys.readouterr()
    assert json.loads(second.out)["created"] == []
    assert "0 new proposal(s), 3 already proposed" in second.err


def test_cli_rejects_bad_window(capsys):
    with pytest.raises(SystemExit):
        actions.main(["propose", "--since-days", "0"])
