"""Approval: status moves only along TRANSITIONS, every move is audited, facts are re-checked. No network."""
import json
import sqlite3
from datetime import datetime, timedelta

import pytest

from merchant_ops import actions
from merchant_ops.actions import (MAX_PROPOSAL_AGE, STATUSES, TRANSITIONS, ProposalNotFound,
                                  TransitionRefused, approve, audit_log, connect_store,
                                  list_proposals, propose_from_triage, reject, transition)
from merchant_ops.seed_db import seed
from merchant_ops.tools import get_failed_payments

NOW = datetime(2026, 12, 1, 12, 0, 0)
LATER = NOW + timedelta(hours=2)


@pytest.fixture
def db(tmp_path):
    # Function-scoped: some tests write payments to simulate a customer paying.
    return seed(tmp_path / "merchant.db", now=NOW)


@pytest.fixture
def store(tmp_path):
    return tmp_path / "actions.db"


def _triage_from_tools(db, limit=3):
    """A triage-shaped result built straight from the tool, so no LLM is needed."""
    from merchant_ops.triage import _item
    orders = get_failed_payments(30, limit, now=NOW, db_path=db)["items"]
    return {"status": "ok", "items": [_item(o, "") for o in orders]}


@pytest.fixture
def proposals(db, store):
    return propose_from_triage(_triage_from_tools(db), store=store, now=NOW)["created"]


def add_payment(db, order_id, status, at):
    """Simulate the merchant's system recording a new attempt (tests only)."""
    digits = order_id.split("-", 1)[1]
    with sqlite3.connect(db) as con:
        # The merchant DB stores either legacy ID format; use the one this order has.
        (raw_id,) = con.execute("SELECT id FROM orders WHERE id IN (?, ?)",
                                (f"ORD-{digits}", f"ord_{digits}")).fetchone()
        con.execute("INSERT INTO payments (order_id, status, failure_reason, attempted_at) "
                    "VALUES (?, ?, ?, ?)", (raw_id, status,
                                             None if status == "success" else "bank_timeout",
                                             at.isoformat(timespec="seconds")))


# ---- the state machine is data ----

PATH_TO = {"pending": [], "approved": [("pending", "approved")],
           "sending": [("pending", "approved"), ("approved", "sending")]}



def test_transitions_only_use_known_statuses():
    assert {s for pair in TRANSITIONS for s in pair} <= set(STATUSES)
    # Terminal states never move again; every non-terminal state has a way out.
    assert {src for src, _ in TRANSITIONS} == set(PATH_TO)


@pytest.mark.parametrize("src,dst", sorted(TRANSITIONS))
def test_every_allowed_transition_works_and_is_audited(store, proposals, src, dst):
    pid = proposals[0]["id"]
    with closing_store(store) as con:
        for a, b in PATH_TO[src]:  # walk an allowed path to `src` first
            with con:
                transition(con, pid, a, b, actor="asha", now=LATER)
        with con:
            row = transition(con, pid, src, dst, actor="asha", now=LATER, note="n")
    assert row["status"] == dst
    last = audit_log(store=store, proposal_id=pid)[-1]
    assert (last["from_status"], last["to_status"], last["actor"], last["note"]) == \
        (src, dst, "asha", "n")


@pytest.mark.parametrize("src,dst", sorted(
    (a, b) for a in STATUSES for b in STATUSES if (a, b) not in TRANSITIONS))
def test_every_other_transition_is_refused(store, proposals, src, dst):
    pid = proposals[0]["id"]
    with closing_store(store) as con:
        with pytest.raises(TransitionRefused):
            with con:
                transition(con, pid, src, dst, actor="asha", now=LATER)
        assert actions._get(con, pid)["status"] == "pending"
    assert len(audit_log(store=store, proposal_id=pid)) == 1  # only the creation row


def test_compare_and_set_refuses_a_stale_status(store, proposals):
    # Two approvers load the same pending proposal; the second must not overwrite the first.
    pid = proposals[0]["id"]
    with closing_store(store) as con:
        with con:
            transition(con, pid, "pending", "rejected", actor="ravi", now=LATER, note="dup")
        with pytest.raises(TransitionRefused, match="is rejected, not pending"):
            with con:
                transition(con, pid, "pending", "approved", actor="asha", now=LATER)


def test_transition_needs_an_actor(store, proposals):
    with closing_store(store) as con, pytest.raises(TransitionRefused, match="actor"):
        transition(con, proposals[0]["id"], "pending", "approved", actor=" ", now=LATER)


# ---- approve / reject ----

def test_approve_records_who_and_when(db, store, proposals):
    pid = proposals[0]["id"]
    out = approve(pid, approver="asha", note="looks right", store=store, db_path=db, now=LATER)
    assert out["status"] == "approved" and "expired_reason" not in out
    log = audit_log(store=store, proposal_id=pid)
    assert [(r["from_status"], r["to_status"], r["actor"]) for r in log] == \
        [(None, "pending", "triage"), ("pending", "approved", "asha")]
    assert log[1]["at"] == "2026-12-01T14:00:00" and log[1]["note"] == "looks right"


def test_cannot_approve_twice_or_after_rejection(db, store, proposals):
    a, b = proposals[0]["id"], proposals[1]["id"]
    approve(a, approver="asha", store=store, db_path=db, now=LATER)
    with pytest.raises(TransitionRefused, match="is approved"):
        approve(a, approver="ravi", store=store, db_path=db, now=LATER)
    reject(b, approver="asha", reason="customer called us", store=store, now=LATER)
    with pytest.raises(TransitionRefused, match="is rejected"):
        approve(b, approver="asha", store=store, db_path=db, now=LATER)


def test_reject_needs_a_reason(store, proposals):
    for reason in ("", "   "):
        with pytest.raises(TransitionRefused, match="reason"):
            reject(proposals[0]["id"], approver="asha", reason=reason, store=store, now=LATER)
    out = reject(proposals[0]["id"], approver="asha", reason=" duplicate ", store=store, now=LATER)
    assert out["status"] == "rejected"
    assert audit_log(store=store, proposal_id=out["id"])[-1]["note"] == "duplicate"


def test_unknown_proposal(db, store, proposals):
    with pytest.raises(ProposalNotFound):
        approve(999, approver="asha", store=store, db_path=db, now=LATER)
    with pytest.raises(ProposalNotFound):
        reject(999, approver="asha", reason="x", store=store, now=LATER)


# ---- facts are re-checked before approval ----

def test_stale_proposal_expires_instead_of_approving(db, store, proposals):
    pid = proposals[0]["id"]
    out = approve(pid, approver="asha", store=store, db_path=db,
                  now=NOW + MAX_PROPOSAL_AGE + timedelta(minutes=1))
    assert out["status"] == "expired" and "day(s) old" in out["expired_reason"]
    last = audit_log(store=store, proposal_id=pid)[-1]
    assert (last["to_status"], last["actor"]) == ("expired", "asha")
    assert last["note"] == out["expired_reason"]


def test_paid_order_expires_instead_of_approving(db, store, proposals):
    p = proposals[0]
    add_payment(db, p["order_id"], "success", NOW)
    out = approve(p["id"], approver="asha", store=store, db_path=db, now=LATER)
    assert out["status"] == "expired" and "paid" in out["expired_reason"]


def test_newer_failure_expires_the_old_proposal(db, store, proposals):
    p = proposals[0]
    add_payment(db, p["order_id"], "failed", NOW)
    out = approve(p["id"], approver="asha", store=store, db_path=db, now=LATER)
    assert out["status"] == "expired" and "failed again" in out["expired_reason"]


def test_unreachable_merchant_db_neither_approves_nor_expires(store, proposals, tmp_path):
    pid = proposals[0]["id"]
    with pytest.raises(sqlite3.OperationalError):
        approve(pid, approver="asha", store=store, db_path=tmp_path / "missing.db", now=LATER)
    assert list_proposals(store=store)[0]["status"] == "pending"


# ---- the audit log ----

def test_proposing_writes_one_creation_row_and_reruns_write_none(db, store, proposals):
    propose_from_triage(_triage_from_tools(db), store=store, now=LATER)
    log = audit_log(store=store)
    assert len(log) == 3
    assert {(r["from_status"], r["to_status"], r["actor"]) for r in log} == \
        {(None, "pending", "triage")}


def test_audit_log_is_append_only(store, proposals):
    with closing_store(store) as con:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute("UPDATE audit_log SET actor = 'someone else'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute("DELETE FROM audit_log")


# ---- CLI ----

def test_cli_list_approve_reject_log(db, store, proposals, monkeypatch, capsys):
    monkeypatch.setenv("ACTIONS_DB", str(store))
    monkeypatch.setenv("MERCHANT_DB", str(db))
    # The CLI uses the real clock; keep the proposals fresh relative to it.
    with sqlite3.connect(store) as con:
        con.execute("UPDATE proposals SET created_at = ?",
                    (datetime.now().isoformat(timespec="seconds"),))
    a, b = proposals[0]["id"], proposals[1]["id"]

    assert actions.main(["list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [p["id"] for p in listed] == [p["id"] for p in proposals]
    assert all(p["message"] for p in listed)  # the approver sees the exact text

    assert actions.main(["approve", str(a), "--by", "asha"]) == 0
    assert "approved. Nothing was sent yet." in capsys.readouterr().err
    assert actions.main(["reject", str(b), "--by", "asha", "--reason", "called already"]) == 0
    capsys.readouterr()

    assert actions.main(["list"]) == 0
    assert [p["id"] for p in json.loads(capsys.readouterr().out)] == [proposals[2]["id"]]

    assert actions.main(["log"]) == 0
    log = json.loads(capsys.readouterr().out)
    assert [(r["proposal_id"], r["to_status"]) for r in log[-2:]] == \
        [(a, "approved"), (b, "rejected")]

    assert actions.main(["approve", str(a), "--by", "asha"]) == 1
    assert "Error: proposal" in capsys.readouterr().err


def test_cli_approve_of_paid_order_says_why(db, store, proposals, monkeypatch, capsys):
    monkeypatch.setenv("ACTIONS_DB", str(store))
    monkeypatch.setenv("MERCHANT_DB", str(db))
    with sqlite3.connect(store) as con:
        con.execute("UPDATE proposals SET created_at = ?",
                    (datetime.now().isoformat(timespec="seconds"),))
    add_payment(db, proposals[0]["order_id"], "success", NOW)
    assert actions.main(["approve", str(proposals[0]["id"]), "--by", "asha"]) == 1
    assert "NOT approved and is now expired: the customer has paid" in capsys.readouterr().err


def test_cli_reject_requires_reason():
    with pytest.raises(SystemExit):
        actions.main(["reject", "1", "--by", "asha"])


def closing_store(store):
    from contextlib import closing
    return closing(connect_store(store))
