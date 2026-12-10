"""The MCP server exposes all 4 connector tools and never returns empty results."""
import json
import os
import sys
from pathlib import Path

import anyio
import pytest
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from merchant_ops import tools
from merchant_ops.agent_tools import SYSTEM_ERROR_MESSAGE
from merchant_ops.mcp_server import mcp
from merchant_ops.seed_db import seed

TOOLS = {"get_failed_payments", "get_order", "get_customer", "summarize_failures",
         "list_pending_actions", "propose_recovery"}


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    # Seeded relative to "now" so the default 30-day window has failures in it.
    return seed(tmp_path_factory.mktemp("data") / "merchant.db")


@pytest.fixture
def use_db(db, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(db))
    return db


def call(name: str, args: dict | None = None, server=mcp) -> dict:
    async def go():
        async with Client(server) as client:
            result = await client.call_tool(name, args or {})
            assert not result.is_error, result.content
            return json.loads(result.content[0].text)
    return anyio.run(go)


def list_tools(server=mcp):
    async def go():
        async with Client(server) as client:
            return (await client.list_tools()).tools
    return anyio.run(go)


def test_exposes_all_tools_with_the_right_annotations():
    tools = {t.name: t for t in list_tools()}
    assert set(tools) == TOOLS
    for t in tools.values():
        assert t.description, f"{t.name} needs a docstring: it is the model's prompt"
        # Only propose_recovery writes, and it never deletes or overwrites anything.
        assert t.annotations.read_only_hint is (t.name != "propose_recovery")
        assert t.annotations.destructive_hint is False
        assert t.annotations.idempotent_hint is True


def test_summarize_failures(use_db):
    out = call("summarize_failures", {"since_days": 30})
    assert out["failed_orders"] > 0
    assert out["total_inr"] == pytest.approx(sum(b["amount_inr"] for b in out["by_reason"].values()))


def test_get_failed_payments_paginates(use_db):
    out = call("get_failed_payments", {"since_days": 60, "limit": 3})
    assert out["limit"] == 3 and len(out["items"]) == 3 and out["total"] >= 3


def test_get_order_accepts_both_id_formats(use_db):
    order_id = call("get_failed_payments", {"since_days": 60, "limit": 1})["items"][0]["order_id"]
    digits = order_id.split("-")[1]
    a = call("get_order", {"order_id": order_id})
    b = call("get_order", {"order_id": f"ord_{digits}"})
    assert a == b and a["order_id"] == order_id and a["payments"]


def test_get_customer(use_db):
    customer_id = call("get_failed_payments", {"since_days": 60, "limit": 1})["items"][0]["customer_id"]
    out = call("get_customer", {"customer_id": customer_id})
    assert "error" not in out and out["name"]


@pytest.mark.parametrize("name,args,message", [
    ("get_order", {"order_id": "ORD-999999"}, "ORD-999999 not found"),
    ("get_order", {"order_id": "not-an-order"}, "Unrecognised order id"),
    ("get_customer", {"customer_id": 999999}, "Customer 999999 not found"),
])
def test_missing_or_bad_input_returns_error_not_empty(use_db, name, args, message):
    out = call(name, args)
    assert out["kind"] == "user" and set(out) == {"error", "kind"}
    assert message in out["error"]


@pytest.mark.parametrize("name,args", [
    ("get_failed_payments", {"since_days": 0}),
    ("summarize_failures", {"since_days": -5}),
    ("summarize_failures", {"since_days": tools.MAX_SINCE_DAYS + 1}),
])
def test_out_of_range_input_is_refused_by_the_schema(use_db, name, args):
    """The MCP layer checks the advertised schema before our code runs."""
    async def go():
        async with Client(mcp) as client:
            return await client.call_tool(name, args)
    result = anyio.run(go)
    assert result.is_error and "since_days" in result.content[0].text


def test_missing_database_returns_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(tmp_path / "nope.db"))
    out = call("summarize_failures")
    # MCP clients send results to their own model too, so they get the calm text;
    # the details are in the server's log (stderr for a stdio server).
    assert out == {"error": SYSTEM_ERROR_MESSAGE, "kind": "system"}
    assert "seed_db" not in out["error"]


def test_runs_as_module_over_stdio(db):
    """`python -m merchant_ops.mcp_server` starts and serves tools to a real stdio client."""
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "MERCHANT_DB": str(db),
           "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    server = StdioServerParameters(command=sys.executable, args=["-m", "merchant_ops.mcp_server"],
                                   env=env)
    assert {t.name for t in list_tools(server)} == TOOLS
    assert call("summarize_failures", server=server)["failed_orders"] > 0
