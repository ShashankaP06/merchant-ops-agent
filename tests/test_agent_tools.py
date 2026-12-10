import inspect
import json
from datetime import datetime

import pytest

from merchant_ops import agent_tools, tools
from merchant_ops.agent_tools import TOOL_SCHEMAS, run_tool
from merchant_ops.seed_db import seed

NOW = datetime(2026, 12, 1, 12, 0, 0)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


def call(name, args, db, **kw):
    """run_tool with a dict for convenience; the model itself sends a JSON string."""
    raw = run_tool(name, json.dumps(args) if isinstance(args, dict) else args,
                   db_path=db, now=NOW, **kw)
    assert isinstance(raw, str)
    return json.loads(raw)  # every result, success or error, must be valid JSON


# ---- schemas ----

def test_four_tools_in_openai_format():
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    assert names == ["get_failed_payments", "get_order", "get_customer", "summarize_failures"]
    for s in TOOL_SCHEMAS:
        assert s["type"] == "function"
        fn = s["function"]
        assert fn["description"].strip()
        assert fn["parameters"]["type"] == "object"
        assert set(fn["parameters"]["required"]) <= set(fn["parameters"]["properties"])
        json.dumps(s)  # must be serialisable to send to the API


@pytest.mark.parametrize("schema", TOOL_SCHEMAS, ids=lambda s: s["function"]["name"])
def test_schema_maps_to_real_function_and_params(schema):
    name = schema["function"]["name"]
    fn = getattr(tools, name)
    assert callable(fn)
    params = inspect.signature(fn).parameters
    for prop in schema["function"]["parameters"]["properties"]:
        assert prop in params, f"{name}: schema exposes {prop!r} but the function has no such param"


@pytest.mark.parametrize("hidden", ["db_path", "now"])
def test_internal_params_hidden_from_model(hidden):
    for s in TOOL_SCHEMAS:
        assert hidden not in s["function"]["parameters"]["properties"]


# ---- happy paths ----

def test_get_failed_payments(db):
    out = call("get_failed_payments", {"since_days": 30, "limit": 5}, db)
    assert out["limit"] == 5 and len(out["items"]) == 5
    assert out["total"] == 19
    assert out["items"][0]["order_id"].startswith("ORD-")


def test_get_failed_payments_defaults_with_empty_arguments(db):
    for empty in ("{}", "", None):
        out = call("get_failed_payments", empty, db)
        assert out["limit"] == 20 and out["offset"] == 0


def test_get_order_accepts_both_id_formats(db):
    order_id = call("get_failed_payments", {"limit": 1}, db)["items"][0]["order_id"]
    out = call("get_order", {"order_id": order_id}, db)
    assert out["order_id"] == order_id and out["payments"]
    messy = order_id.replace("ORD-", "ord_")
    assert call("get_order", {"order_id": messy}, db)["order_id"] == order_id


def test_get_customer(db):
    cid = call("get_failed_payments", {"limit": 1}, db)["items"][0]["customer_id"]
    out = call("get_customer", {"customer_id": cid}, db)
    assert "name" in out and "has_email" in out  # contact details themselves: see test_privacy.py


def test_summarize_failures(db):
    out = call("summarize_failures", {"since_days": 30}, db)
    assert out["failed_orders"] == 19
    assert out["total_inr"] == pytest.approx(18463.48)


# ---- errors come back as {"error": ...}, never raised ----

def assert_error(out, *fragments):
    assert set(out) == {"error"}, out
    for f in fragments:
        assert f in out["error"]


def test_unknown_tool(db):
    assert_error(call("delete_all_orders", {}, db), "Unknown tool", "get_order")


@pytest.mark.parametrize("bad", ["{not json", "[1, 2", "{'order_id': 'ORD-1001'}"])
def test_bad_json(db, bad):
    assert_error(call("get_order", bad, db), "not valid JSON")


def test_arguments_must_be_a_string(db):
    assert_error(json.loads(run_tool("get_order", {"order_id": "ORD-1001"}, db_path=db)),
                 "must be a JSON string")


@pytest.mark.parametrize("args,fragment", [
    ('["ORD-1001"]', "JSON object"),
    ({}, "Missing required"),
    ({"order_id": 1001}, "must be of type string"),
    ({"order_id": "ORD-1001", "db_path": "/etc/passwd"}, "Unknown argument"),
])
def test_wrong_args_get_order(db, args, fragment):
    assert_error(call("get_order", args, db), fragment)


@pytest.mark.parametrize("args,fragment", [
    ({"limit": "5"}, "must be of type integer"),
    ({"limit": True}, "must be of type integer"),  # bool is an int in Python
    ({"limit": 10_000}, "<= 50"),                  # the 10,000-row ask
    ({"limit": 0}, ">= 1"),
    ({"offset": -1}, ">= 0"),
    ({"since_days": 0}, ">= 1"),
    ({"now": "2030-01-01"}, "Unknown argument"),
])
def test_wrong_args_get_failed_payments(db, args, fragment):
    assert_error(call("get_failed_payments", args, db), fragment)


def test_unknown_order_id(db):
    assert_error(call("get_order", {"order_id": "ORD-99999"}, db), "ORD-99999 not found")


def test_malformed_order_id(db):
    assert_error(call("get_order", {"order_id": "12345"}, db), "Unrecognised order id")


def test_unknown_customer(db):
    assert_error(call("get_customer", {"customer_id": 99999}, db), "Customer 99999 not found", "get_failed_payments")


@pytest.mark.parametrize("name,args", [
    ("get_failed_payments", {}), ("get_order", {"order_id": "ORD-1001"}),
    ("get_customer", {"customer_id": 1}), ("summarize_failures", {}),
])
def test_missing_db(tmp_path, name, args):
    out = call(name, args, tmp_path / "nope.db")
    assert_error(out, "database unavailable", "seed_db")


def test_unexpected_exception_is_caught(db, monkeypatch):
    def boom(**_):
        raise RuntimeError("kaboom")
    monkeypatch.setitem(agent_tools._REGISTRY, "summarize_failures", boom)
    assert_error(call("summarize_failures", {}, db), "RuntimeError", "kaboom")
