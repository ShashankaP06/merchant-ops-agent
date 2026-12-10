"""Contract test: the MCP server and the agent expose the same tools, the same way.

There are two ways into the connector: `mcp_server.py` (Claude Desktop, the
Inspector, any MCP client) and `agent_tools.run_tool` (our own agent). This file
fails if they drift: different tool names, parameters, limits, descriptions,
errors or visible data for the same input (ticket #12, GitHub issue #20).

Intentional differences, kept on purpose and checked below:

1. Who rejects out-of-schema input. The MCP SDK validates arguments against
   the advertised inputSchema before our code runs, so a value out of range or
   of the wrong type comes back as a protocol-level tool error (is_error=True)
   with pydantic's wording. run_tool returns {"error": ...}. Both refuse it.
2. Unknown arguments. The MCP SDK drops keys it does not know; run_tool names
   them in an error so the model can fix its call. Either way a hidden
   parameter such as db_path or now can never reach the function.
3. Schema decoration. FastMCP adds "title" and "default" to each property;
   the agent schema states defaults in the description instead.
"""
import json

import anyio
import pytest
from mcp.client import Client

from merchant_ops import tools
from merchant_ops.agent_tools import TOOL_SCHEMAS, run_tool
from merchant_ops.mcp_server import mcp
from merchant_ops.seed_db import seed

AGENT = {s["function"]["name"]: s["function"] for s in TOOL_SCHEMAS}
COMPARED_KEYS = ("type", "minimum", "maximum", "description")


def mcp_tools() -> dict:
    async def go():
        async with Client(mcp) as client:
            return {t.name: t for t in (await client.list_tools()).tools}
    return anyio.run(go)


def via_mcp(name: str, args: dict):
    """(refused_by_protocol, parsed_result_or_None)."""
    async def go():
        async with Client(mcp) as client:
            return await client.call_tool(name, args)
    result = anyio.run(go)
    if result.is_error:
        return True, None
    return False, json.loads(result.content[0].text)


def via_agent(name: str, args: dict) -> dict:
    return json.loads(run_tool(name, json.dumps(args)))


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    # Seeded relative to the real "now": the MCP server has no way to pin time.
    return seed(tmp_path_factory.mktemp("data") / "merchant.db")


@pytest.fixture
def use_db(db, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(db))
    return db


# ---- the definitions match ----

def test_same_tool_names():
    assert set(mcp_tools()) == set(AGENT)


@pytest.mark.parametrize("name", sorted(AGENT))
def test_same_description(name):
    assert mcp_tools()[name].description == AGENT[name]["description"]


@pytest.mark.parametrize("name", sorted(AGENT))
def test_same_parameters_and_limits(name):
    mcp_schema = mcp_tools()[name].input_schema
    agent_schema = AGENT[name]["parameters"]

    assert set(mcp_schema["properties"]) == set(agent_schema["properties"])
    assert set(mcp_schema.get("required", [])) == set(agent_schema["required"])
    for param, spec in agent_schema["properties"].items():
        mcp_spec = mcp_schema["properties"][param]
        for key in COMPARED_KEYS:
            assert mcp_spec.get(key) == spec.get(key), f"{name}.{param}: {key} differs"


def test_look_back_limit_is_the_product_constant():
    for name in ("get_failed_payments", "summarize_failures"):
        assert AGENT[name]["parameters"]["properties"]["since_days"]["maximum"] == tools.MAX_SINCE_DAYS
        assert mcp_tools()[name].input_schema["properties"]["since_days"]["maximum"] == tools.MAX_SINCE_DAYS


# ---- the behaviour matches ----

@pytest.mark.parametrize("name,args", [
    ("get_order", {"order_id": "ORD-999999"}),          # no such order
    ("get_order", {"order_id": "not-an-order"}),        # malformed id
    ("get_customer", {"customer_id": 999999}),          # no such customer
])
def test_same_error_for_the_same_bad_input(use_db, name, args):
    refused, out = via_mcp(name, args)
    assert not refused
    assert set(out) == {"error", "kind"} and out["kind"] == "user"
    assert out == via_agent(name, args)


def test_same_error_when_database_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(tmp_path / "nope.db"))
    refused, out = via_mcp("summarize_failures", {})
    assert not refused
    assert out["kind"] == "system" and "seed_db" not in out["error"]
    assert out == via_agent("summarize_failures", {})


@pytest.mark.parametrize("name,args", [
    ("summarize_failures", {"since_days": 0}),
    ("summarize_failures", {"since_days": tools.MAX_SINCE_DAYS + 1}),  # e.g. "the past 18 months"
    ("get_failed_payments", {"limit": tools.MAX_PAGE + 1}),
    ("get_failed_payments", {"offset": -1}),
    ("get_failed_payments", {"limit": "5"}),
    ("get_failed_payments", {"limit": True}),
    ("get_customer", {"customer_id": 0}),
    ("get_order", {}),
])
def test_both_refuse_out_of_schema_input(use_db, name, args):
    """Intentional difference 1: different wording, same outcome (refused)."""
    refused, _ = via_mcp(name, args)
    assert refused, f"MCP accepted {args} for {name}"
    assert "error" in via_agent(name, args)


@pytest.mark.parametrize("name,args", [
    ("summarize_failures", {"since_days": tools.MAX_SINCE_DAYS}),
    ("get_failed_payments", {"since_days": 60, "limit": tools.MAX_PAGE}),
])
def test_both_accept_the_limit_itself(use_db, name, args):
    refused, out = via_mcp(name, args)
    assert not refused and "error" not in out
    assert "error" not in via_agent(name, args)


def test_hidden_params_never_reach_the_function(use_db, tmp_path):
    """Intentional difference 2: MCP drops unknown keys, run_tool rejects them."""
    args = {"db_path": str(tmp_path / "elsewhere.db"), "now": "2030-01-01"}
    refused, out = via_mcp("summarize_failures", args)
    assert not refused and "error" not in out and out["failed_orders"] > 0  # used MERCHANT_DB
    assert "Unknown argument" in via_agent("summarize_failures", args)["error"]


def test_same_customer_view(use_db):
    """Same privacy policy on both sides: no contact details (docs/privacy.md)."""
    customer_id = via_agent("get_failed_payments", {"since_days": 60, "limit": 1})["items"][0]["customer_id"]
    refused, out = via_mcp("get_customer", {"customer_id": customer_id})
    assert not refused
    assert out == via_agent("get_customer", {"customer_id": customer_id})
    assert "emails" not in out and "phone" not in out and "has_email" in out


def test_same_order_result(use_db):
    order_id = via_agent("get_failed_payments", {"since_days": 60, "limit": 1})["items"][0]["order_id"]
    refused, out = via_mcp("get_order", {"order_id": order_id})
    assert not refused and out == via_agent("get_order", {"order_id": order_id})
