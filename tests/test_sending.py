"""Sending: only approved proposals, once each, contact details looked up late and masked. No network."""
import json
import sqlite3
from datetime import datetime, timedelta

import pytest

from merchant_ops import actions
from merchant_ops.actions import (MAX_PROPOSAL_AGE, approve, audit_log, connect_store,
                                  list_proposals, propose_from_triage, reject, transition)
from merchant_ops.seed_db import seed
from merchant_ops.sending import (OutboxSender, final_message, idempotency_key, mask,
                                  send_approved)
from merchant_ops.tools import get_failed_payments
from merchant_ops.triage import _item

NOW = datetime(2026, 12, 1, 12, 0, 0)
LATER = NOW + timedelta(hours=2)


class FakeSender:
    """Records every delivery; can be scripted to fail. Honours idempotency keys."""
    name = "fake"

    def __init__(self, fail_with=None):
        self.fail_with = fail_with
        self.delivered: list[dict] = []

    def send(self, *, channel, to, message, idempotency_key):
        if self.fail_with:
            raise self.fail_with
        dup = any(d["idempotency_key"] == idempotency_key for d in self.delivered)
        if not dup:
            self.delivered.append({"channel": channel, "to": to, "message": message,
                                   "idempotency_key": idempotency_key})
        return {"provider_id": f"fake-{idempotency_key}", "duplicate": dup}


class CrashAfterDelivery(FakeSender):
    """Delivers, then the process 'dies' before we can record it."""

    def send(self, **kw):
        super().send(**kw)
        raise KeyboardInterrupt  # not an Exception: escapes send_approved like a crash


@pytest.fixture
def db(tmp_path):
    return seed(tmp_path / "merchant.db", now=NOW)


@pytest.fixture
def store(tmp_path):
    return tmp_path / "actions.db"


def propose(db, store, limit=3):
    orders = get_failed_payments(30, limit, now=NOW, db_path=db)["items"]
    return propose_from_triage({"status": "ok", "items": [_item(o, "") for o in orders]},
                               store=store, now=NOW)["created"]


@pytest.fixture
def approved(db, store):
    ps = propose(db, store)
    for p in ps[:2]:
        approve(p["id"], approver="asha", store=store, db_path=db, now=LATER)
    return ps  # [approved, approved, pending]


def run(sender, db, store, **kw):
    return send_approved(sender=sender, store=store, db_path=db, now=LATER, **kw)


def status_of(store, pid):
    return next(p for p in list_proposals(store=store) if p["id"] == pid)["status"]


def set_customer(db, customer_id, email, phone):
    with sqlite3.connect(db) as con:
        con.execute("UPDATE customers SET email = ?, phone = ? WHERE id = ?",
                    (email, phone, customer_id))


def add_payment(db, order_id, status, at):
    digits = order_id.split("-", 1)[1]
    with sqlite3.connect(db) as con:
        (raw,) = con.execute("SELECT id FROM orders WHERE id IN (?, ?)",
                             (f"ORD-{digits}", f"ord_{digits}")).fetchone()
        con.execute("INSERT INTO payments (order_id, status, failure_reason, attempted_at) "
                    "VALUES (?, ?, NULL, ?)", (raw, status, at.isoformat(timespec="seconds")))


# ---- only approved, once ----

def test_only_approved_proposals_are_sent(db, store, approved):
    sender = FakeSender()
    out = run(sender, db, store)
    assert [e["id"] for e in out["sent"]] == [approved[0]["id"], approved[1]["id"]]
    assert len(sender.delivered) == 2
    assert status_of(store, approved[0]["id"]) == "sent"
    assert status_of(store, approved[2]["id"]) == "pending"  # never approved, never sent


def test_rejected_proposals_are_never_sent(db, store):
    ps = propose(db, store)
    reject(ps[0]["id"], approver="asha", reason="no", store=store, now=LATER)
    sender = FakeSender()
    run(sender, db, store)
    assert sender.delivered == []


def test_rerun_sends_nothing_new(db, store, approved):
    sender = FakeSender()
    run(sender, db, store)
    again = run(sender, db, store)
    assert again["sent"] == [] and len(sender.delivered) == 2


def test_message_is_the_approved_text_with_the_link_filled_in(db, store, approved):
    sender = FakeSender()
    run(sender, db, store)
    first = sender.delivered[0]
    assert first["message"] == approved[0]["message"].replace(
        "{payment_link}", "https://pay.example.com/orders/ORD-1120")
    assert first["idempotency_key"] == idempotency_key(approved[0])


def test_audit_log_records_sending_then_sent_with_masked_contact(db, store, approved):
    run(FakeSender(), db, store)
    log = audit_log(store=store, proposal_id=approved[0]["id"])
    assert [r["to_status"] for r in log] == ["pending", "approved", "sending", "sent"]
    assert {r["actor"] for r in log[2:]} == {"sender:fake"}
    assert "d***@example.com" in log[-1]["note"]
    assert "divya22@example.com" not in json.dumps(log)


# ---- contact details ----

def test_contact_is_looked_up_at_send_time(db, store, approved):
    set_customer(db, approved[0]["customer_id"], "new.address@example.com", None)
    sender = FakeSender()
    run(sender, db, store)
    assert sender.delivered[0]["to"] == "new.address@example.com"


def test_phone_is_used_when_there_is_no_email(db, store, approved):
    set_customer(db, approved[0]["customer_id"], None, "+91 98765 43210")
    sender = FakeSender()
    out = run(sender, db, store)
    assert sender.delivered[0]["channel"] == "sms"
    assert out["sent"][0]["to"] == "******3210"


def test_no_contact_fails_cleanly(db, store, approved):
    set_customer(db, approved[0]["customer_id"], None, None)
    sender = FakeSender()
    out = run(sender, db, store)
    assert out["failed"][0]["reason"] == "customer has no email or phone on file"
    assert status_of(store, approved[0]["id"]) == "failed"
    assert len(sender.delivered) == 1  # the other one still went out


def test_results_never_contain_raw_contact_details(db, store, approved):
    out = run(FakeSender(), db, store)
    text = json.dumps(out)
    assert "@example.com" in text and "divya22" not in text


def test_mask():
    assert mask("email", "divya22@example.com") == "d***@example.com"
    assert mask("sms", "+91 98765 43210") == "******3210"
    assert mask("team", "ops-team") == "ops-team"


# ---- facts are re-checked ----

def test_paid_order_expires_instead_of_sending(db, store, approved):
    add_payment(db, approved[0]["order_id"], "success", NOW)
    sender = FakeSender()
    out = run(sender, db, store)
    assert out["expired"][0]["id"] == approved[0]["id"]
    assert "paid" in out["expired"][0]["reason"]
    assert [d["idempotency_key"] for d in sender.delivered] == [idempotency_key(approved[1])]


def test_stale_approval_expires(db, store, approved):
    out = send_approved(sender=FakeSender(), store=store, db_path=db,
                        now=NOW + MAX_PROPOSAL_AGE + timedelta(hours=1))
    assert len(out["expired"]) == 2 and out["sent"] == []


# ---- failures and crashes ----

def test_sender_failure_marks_failed_and_logs_without_contact(db, store, approved, caplog):
    out = run(FakeSender(fail_with=ConnectionError("smtp refused divya22@example.com")),
              db, store)
    assert [e["reason"] for e in out["failed"]] == ["sender error (ConnectionError)"] * 2
    assert status_of(store, approved[0]["id"]) == "failed"
    assert "ConnectionError" in caplog.text and "divya22@example.com" not in caplog.text


def test_crash_after_delivery_leaves_it_stuck_not_resent(db, store, approved):
    sender = CrashAfterDelivery()
    with pytest.raises(KeyboardInterrupt):
        run(sender, db, store)
    assert status_of(store, approved[0]["id"]) == "sending"

    plain = FakeSender()
    out = run(plain, db, store)
    assert [e["id"] for e in out["stuck"]] == [approved[0]["id"]]
    assert all(d["idempotency_key"] != idempotency_key(approved[0]) for d in plain.delivered)


def test_retrying_a_stuck_send_reuses_the_key_so_it_is_not_delivered_twice(db, store, approved):
    sender = CrashAfterDelivery()
    with pytest.raises(KeyboardInterrupt):
        run(sender, db, store)
    resend = FakeSender()
    resend.delivered = list(sender.delivered)  # same provider: it already has the first one
    out = run(resend, db, store, retry_stuck=True)
    first = next(e for e in out["sent"] if e["id"] == approved[0]["id"])
    assert first["duplicate"] is True
    assert sum(d["idempotency_key"] == idempotency_key(approved[0])
               for d in resend.delivered) == 1
    assert status_of(store, approved[0]["id"]) == "sent"


def test_a_concurrent_run_cannot_send_the_same_proposal(db, store, approved):
    # Another run moves proposal 1 to `sending` between our read and our update.
    sender = FakeSender()
    original = actions.transition

    def racing_transition(con, pid, src, dst, **kw):
        if (pid, src, dst) == (approved[0]["id"], "approved", "sending"):
            con.execute("UPDATE proposals SET status = 'sending' WHERE id = ?", (pid,))
        return original(con, pid, src, dst, **kw)

    import merchant_ops.sending as sending
    sending.transition = racing_transition
    try:
        out = run(sender, db, store)
    finally:
        sending.transition = original
    assert out["skipped"][0]["id"] == approved[0]["id"]
    assert all(d["idempotency_key"] != idempotency_key(approved[0]) for d in sender.delivered)


# ---- team messages ----

def test_flag_for_human_goes_to_the_team_channel(db, store, monkeypatch):
    monkeypatch.setenv("TEAM_CHANNEL", "#payments-ops")
    order = get_failed_payments(30, 1, now=NOW, db_path=db)["items"][0]
    item = {**_item(order, ""), "failure_reason": "OTHER", "recovery": "flag_for_human"}
    (p,) = propose_from_triage({"status": "ok", "items": [item]}, store=store, now=NOW)["created"]
    with sqlite3.connect(store) as con:  # the seeded order's real reason differs; skip re-check
        con.execute("UPDATE proposals SET status = 'approved' WHERE id = ?", (p["id"],))
    sender = FakeSender()
    run(sender, db, store)
    assert sender.delivered[0]["channel"] == "team"
    assert sender.delivered[0]["to"] == "#payments-ops"


# ---- dry run ----

def test_dry_run_changes_nothing(db, store, approved):
    set_customer(db, approved[1]["customer_id"], None, None)
    before = list_proposals(store=store)
    log_before = audit_log(store=store)
    sender = FakeSender()
    out = run(sender, db, store, dry_run=True)
    assert [e["id"] for e in out["would_send"]] == [approved[0]["id"]]
    assert out["would_send"][0]["to"] == "d***@example.com"
    assert [e["id"] for e in out["would_fail"]] == [approved[1]["id"]]
    assert sender.delivered == []
    assert list_proposals(store=store) == before and audit_log(store=store) == log_before


# ---- re-proposing after a failure ----

def test_failed_or_expired_proposals_can_be_proposed_again(db, store, approved):
    set_customer(db, approved[0]["customer_id"], None, None)
    run(FakeSender(), db, store)  # proposal 1 fails: no contact
    with connect_store(store) as con:
        transition(con, approved[2]["id"], "pending", "expired", actor="t", now=LATER)
    again = propose(db, store)
    assert {p["order_id"] for p in again} == {approved[0]["order_id"], approved[2]["order_id"]}


def test_rejected_or_sent_proposals_are_not_proposed_again(db, store, approved):
    run(FakeSender(), db, store)  # 1 and 2 sent
    reject(approved[2]["id"], approver="asha", reason="no", store=store, now=LATER)
    assert propose(db, store) == []


# ---- migration from the ticket #14 table ----

def test_old_store_is_migrated_and_keeps_ids(tmp_path):
    old = tmp_path / "old.db"
    with sqlite3.connect(old) as con:
        con.executescript("""
        CREATE TABLE proposals (id INTEGER PRIMARY KEY, order_id TEXT NOT NULL,
          customer_id INTEGER, amount_inr REAL, failure_reason TEXT NOT NULL,
          failed_at TEXT NOT NULL, recovery TEXT NOT NULL, audience TEXT NOT NULL,
          message TEXT NOT NULL, rationale TEXT, triage_status TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL,
          UNIQUE (order_id, recovery, failed_at));
        INSERT INTO proposals VALUES (7, 'ORD-1', 1, 10.0, 'BANK_TIMEOUT', 't', 'retry_payment',
          'customer', 'm', NULL, 'ok', 'failed', 'c');
        """)
    con = connect_store(old)
    try:
        assert [r["id"] for r in con.execute("SELECT id FROM proposals")] == [7]
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
        assert "sqlite_autoindex_proposals_1" not in names and "proposals_one_live" in names
    finally:
        con.close()
    connect_store(old).close()  # idempotent


# ---- CLI ----

def test_cli_send_then_send_again(db, store, tmp_path, monkeypatch, capsys):
    outbox = tmp_path / "outbox.jsonl"
    monkeypatch.setenv("ACTIONS_DB", str(store))
    monkeypatch.setenv("MERCHANT_DB", str(db))
    monkeypatch.setenv("OUTBOX_PATH", str(outbox))
    ps = propose(db, store)
    with sqlite3.connect(store) as con:  # the CLI uses the real clock
        con.execute("UPDATE proposals SET created_at = ?",
                    (datetime.now().isoformat(timespec="seconds"),))
    approve(ps[0]["id"], approver="asha", store=store, db_path=db)

    assert actions.main(["send", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["would_send"][0]["id"] == ps[0]["id"]
    assert not outbox.exists()

    assert actions.main(["send"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["sent"][0]["to"] == "d***@example.com"
    assert "divya22@example.com" not in out.out + out.err
    lines = outbox.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["to"] == "divya22@example.com"

    assert actions.main(["send"]) == 0
    assert json.loads(capsys.readouterr().out)["sent"] == []
    assert len(outbox.read_text().splitlines()) == 1


def test_outbox_sender_honours_idempotency_keys(tmp_path):
    box = OutboxSender(tmp_path / "o.jsonl")
    first = box.send(channel="email", to="a@b.c", message="hi", idempotency_key="k1")
    second = box.send(channel="email", to="a@b.c", message="hi", idempotency_key="k1")
    assert (first["duplicate"], second["duplicate"]) == (False, True)
    assert len((tmp_path / "o.jsonl").read_text().splitlines()) == 1
