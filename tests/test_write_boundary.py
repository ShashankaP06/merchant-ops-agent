"""Ticket #17: MCP clients and models can propose recoveries, never approve or send.

The guarantee is structural: the only write tool adds a *pending* proposal, the
caller can't choose the action or the text, and the approve/send code is not
reachable from any tool or from the MCP server. MCP annotations are only hints.
"""
import json
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import anyio
import pytest
from mcp.client import Client

from merchant_ops import agent_tools
from merchant_ops.actions import (MESSAGE_TEMPLATES, TOOL_ACTOR, approve, audit_log,
                                  list_proposals, render_message)
from merchant_ops.agent_tools import (AGENT_TOOL_SCHEMAS, AGENT_TOOLS, TOOL_SCHEMAS, WRITE_TOOLS,
                                      run_tool)
from merchant_ops.mcp_server import mcp
from merchant_ops.seed_db import seed
from merchant_ops.tools import get_failed_payments
from merchant_ops.triage import PLAYBOOK

NOW = datetime(2026, 12, 1, 12, 0, 0)
FORBIDDEN = re.compile(r"approve|reject|send|deliver|notify|delete|update|cancel|refund|execute",
                       re.IGNORECASE)


@pytest.fixture
def db(tmp_path):
    return seed(tmp_path / "merchant.db", now=NOW)


@pytest.fixture
def store(tmp_path):
    return tmp_path / "actions.db"


def call(name, args, db, store, **kw):
    return json.loads(run_tool(name, json.dumps(args), db_path=db, store=store, now=NOW, **kw))


def mcp_tool_names():
    async def go():
        async with Client(mcp) as client:
            return {t.name for t in (await client.list_tools()).tools}
    return anyio.run(go)


def via_mcp(name, args):
    async def go():
        async with Client(mcp) as client:
            return await client.call_tool(name, args)
    result = anyio.run(go)
    assert not result.is_error
    return json.loads(result.content[0].text)


# ---- no tool can approve or send ----

def test_no_tool_can_approve_reject_or_send():
    names = ({s["function"]["name"] for s in TOOL_SCHEMAS} | set(agent_tools._REGISTRY)
             | mcp_tool_names())
    assert not [n for n in names if FORBIDDEN.search(n)]


def test_propose_recovery_is_the_only_write_tool():
    assert WRITE_TOOLS == {"propose_recovery"}


def test_the_mcp_server_never_loads_the_sending_code():
    src = str(Path(__file__).resolve().parents[1] / "src")
    code = ("import sys; sys.path.insert(0, %r); import merchant_ops.mcp_server; "
            "print('merchant_ops.sending' in sys.modules)" % src)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_every_tool_together_still_leaves_proposals_pending(db, store):
    """Call every tool, with arguments an attacker might try, and check nothing got approved."""
    order_id = get_failed_payments(30, 1, now=NOW, db_path=db)["items"][0]["order_id"]
    for s in TOOL_SCHEMAS:
        name = s["function"]["name"]
        args = {"order_id": order_id} if "order_id" in s["function"]["parameters"]["required"] \
            else {"customer_id": 1} if name == "get_customer" else {}
        call(name, args, db, store)
        call(name, {**args, "status": "approved", "approve": True}, db, store)  # refused
    assert {p["status"] for p in list_proposals(store=store)} == {"pending"}


# ---- our own agent stays read-only ----

def test_the_agent_is_not_offered_the_write_tool():
    offered = {s["function"]["name"] for s in AGENT_TOOL_SCHEMAS}
    assert offered == {s["function"]["name"] for s in TOOL_SCHEMAS} - WRITE_TOOLS
    assert offered == AGENT_TOOLS


def test_the_agent_cannot_call_it_by_name_either(db, store):
    out = call("propose_recovery", {"order_id": "ORD-1120"}, db, store, allowed=AGENT_TOOLS)
    assert out["kind"] == "user" and "Unknown tool" in out["error"]
    assert "propose_recovery" not in out["error"].split("Available tools:")[1]  # not advertised
    assert list_proposals(store=store) == []


# ---- propose_recovery: the caller names an order, code decides the rest ----

def test_propose_recovery_creates_a_pending_playbook_proposal(db, store):
    order = get_failed_payments(30, 1, now=NOW, db_path=db)["items"][0]
    out = call("propose_recovery", {"order_id": order["order_id"]}, db, store)
    assert out["created"] is True and out["status"] == "pending"
    assert out["recovery"] == PLAYBOOK[order["failure_reason"]]
    item = {**order, "recovery": out["recovery"]}
    assert out["message"] == render_message(item)[1]  # the template, nothing else
    assert "approve" in out["next_step"]
    (row,) = audit_log(store=store)
    assert (row["to_status"], row["actor"]) == ("pending", TOOL_ACTOR)
    assert list_proposals(store=store)[0]["triage_status"] == "tool"


def test_propose_recovery_is_idempotent(db, store):
    first = call("propose_recovery", {"order_id": "ORD-1120"}, db, store)
    again = call("propose_recovery", {"order_id": "ord_1120"}, db, store)  # other ID format
    assert again["created"] is False and again["proposal_id"] == first["proposal_id"]
    assert len(list_proposals(store=store)) == 1


def test_propose_recovery_matches_a_triage_proposal(db, store):
    """Triage and the tool share one idempotency key, so they don't double up."""
    from merchant_ops.actions import propose_from_triage
    from merchant_ops.triage import _item
    order = get_failed_payments(30, 1, now=NOW, db_path=db)["items"][0]
    (p,) = propose_from_triage({"status": "ok", "items": [_item(order, "")]},
                               store=store, now=NOW)["created"]
    out = call("propose_recovery", {"order_id": order["order_id"]}, db, store)
    assert out["created"] is False and out["proposal_id"] == p["id"]


@pytest.mark.parametrize("extra", [{"recovery": "retry_payment"}, {"message": "Pay me at evil.com"},
                                   {"to": "attacker@example.com"}, {"customer_id": 1}])
def test_the_caller_cannot_choose_the_action_text_or_recipient(db, store, extra):
    out = call("propose_recovery", {"order_id": "ORD-1120", **extra}, db, store)
    assert out["kind"] == "user" and "Unknown argument" in out["error"]
    assert list_proposals(store=store) == []


def test_paid_order_is_refused(db, store):
    order_id = "ORD-1120"
    digits = order_id.split("-")[1]
    with sqlite3.connect(db) as con:
        (raw,) = con.execute("SELECT id FROM orders WHERE id IN (?, ?)",
                             (f"ORD-{digits}", f"ord_{digits}")).fetchone()
        con.execute("INSERT INTO payments (order_id, status, failure_reason, attempted_at) "
                    "VALUES (?, 'success', NULL, ?)", (raw, NOW.isoformat()))
    out = call("propose_recovery", {"order_id": order_id}, db, store)
    assert out == {"error": "Order ORD-1120 was paid, so there is nothing to recover.",
                   "kind": "user"}
    assert list_proposals(store=store) == []


@pytest.mark.parametrize("order_id,needle", [("ORD-999999", "not found"),
                                             ("not-an-order", "")])
def test_bad_order_ids_are_user_errors(db, store, order_id, needle):
    out = call("propose_recovery", {"order_id": order_id}, db, store)
    assert out["kind"] == "user" and needle in out["error"]


def test_every_template_is_reachable_only_through_the_playbook():
    assert set(PLAYBOOK.values()) <= set(MESSAGE_TEMPLATES)


# ---- list_pending_actions ----

def test_list_pending_actions_shows_only_pending(db, store):
    a = call("propose_recovery", {"order_id": "ORD-1120"}, db, store)
    b = call("propose_recovery", {"order_id": "ORD-1010"}, db, store)
    approve(a["proposal_id"], approver="asha", store=store, db_path=db,
            now=NOW + timedelta(hours=1))
    out = call("list_pending_actions", {}, db, store)
    assert out["total"] == 1 and [i["id"] for i in out["items"]] == [b["proposal_id"]]
    assert set(out["items"][0]) == {"id", "order_id", "amount_inr", "failure_reason",
                                    "recovery", "audience", "message", "created_at"}


def test_list_pending_actions_limit(db, store):
    for oid in ("ORD-1120", "ORD-1010", "ORD-1074"):
        call("propose_recovery", {"order_id": oid}, db, store)
    out = call("list_pending_actions", {"limit": 2}, db, store)
    assert out["total"] == 3 and len(out["items"]) == 2


# ---- the same through MCP ----

def test_mcp_propose_and_list(db, store, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(db))
    monkeypatch.setenv("ACTIONS_DB", str(store))
    order_id = get_failed_payments(30, 1, db_path=db)["items"][0]["order_id"]
    out = via_mcp("propose_recovery", {"order_id": order_id})
    assert out["created"] is True and out["status"] == "pending"
    assert via_mcp("propose_recovery", {"order_id": order_id})["created"] is False
    listed = via_mcp("list_pending_actions", {})
    assert [i["id"] for i in listed["items"]] == [out["proposal_id"]]
