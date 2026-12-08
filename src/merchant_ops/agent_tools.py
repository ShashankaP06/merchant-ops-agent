"""Tool definitions and a safe dispatcher for the tool-calling agent.

The agent loop needs two things before a model can use our connector:

1. TOOL_SCHEMAS: what each tool is, in the OpenAI-style format that
   `LLMClient.chat(messages, tools=...)` passes to every provider.
2. run_tool(name, arguments): runs the tool the model asked for and always
   hands back a JSON string, so the loop can append it as a `tool` message.

Safety comes from three layers:

- Allow-list: only functions in `_REGISTRY` can run. The model sends a name,
  never code, so an unknown name is just an error message.
- Validation against the schema: unknown keys (e.g. `db_path`), missing
  required keys, wrong types and out-of-range numbers are rejected before any
  function runs. The schema is the single source of truth, so what we tell
  the model and what we enforce cannot drift apart.
- Never raise: every failure becomes {"error": "..."} the model can read and
  recover from (try another ID, tell the user). An exception would crash the
  agent loop instead.

`db_path` and `now` are not in the schemas: they are decided by our code
(config and tests), never by the model.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime
from typing import Any

from merchant_ops import tools

_REASONS = "INSUFFICIENT_FUNDS, BANK_TIMEOUT, CARD_EXPIRED, UPI_PIN_INCORRECT, OTHER or UNKNOWN"

_SINCE_DAYS = {
    "type": "integer",
    "minimum": 1,
    "maximum": 365,
    "description": "Look-back window in days (1 to 365). Default 30.",
}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _fn(
        "get_failed_payments",
        "List orders whose most recent payment attempt FAILED in the last since_days days, "
        "newest first. Orders that later succeeded on retry are excluded, so every item is "
        "revenue currently lost. Paginated: the response has total, limit, offset and items; "
        "fetch the next page with offset += limit while offset < total. Each item has "
        f"order_id, customer_id, amount_inr, failure_reason ({_REASONS}), attempts and "
        "last_attempt_at. For totals or 'top reason' questions use summarize_failures instead.",
        {
            "since_days": _SINCE_DAYS,
            "limit": {"type": "integer", "minimum": 1, "maximum": tools.MAX_PAGE,
                      "description": f"Page size, 1 to {tools.MAX_PAGE}. Default 20."},
            "offset": {"type": "integer", "minimum": 0,
                       "description": "Number of items to skip. Default 0."},
        },
        [],
    ),
    _fn(
        "get_order",
        "Get one order and its full payment-attempt history, oldest attempt first. "
        "Use it to see why and how often a specific order failed. Returns order_id, "
        "customer_id, amount_inr, created_at and payments (payment_id, status "
        "FAILED/SUCCESS/UNKNOWN, failure_reason, attempted_at).",
        {
            "order_id": {"type": "string",
                         "description": "Order ID such as 'ORD-1001' ('ord_1001' also works)."},
        },
        ["order_id"],
    ),
    _fn(
        "get_customer",
        "Get a customer's profile by numeric customer_id (as returned by get_failed_payments "
        "or get_order). Duplicate records for the same person are merged: returns the "
        "canonical customer_id, name, all known emails, phone and duplicate_record_ids.",
        {
            "customer_id": {"type": "integer", "minimum": 1,
                            "description": "Numeric customer ID, e.g. 7."},
        },
        ["customer_id"],
    ),
    _fn(
        "summarize_failures",
        "Summarise revenue lost to failed payments in the last since_days days, across ALL "
        "failed orders (not one page). Returns failed_orders, total_inr and by_reason "
        "{reason: {count, amount_inr}} sorted largest loss first. Use it for 'how much did we "
        "lose' and 'what is the top failure reason' questions.",
        {"since_days": _SINCE_DAYS},
        [],
    ),
]

# The allow-list. Only these functions can ever be called by the model.
_REGISTRY: dict[str, Callable[..., Any]] = {
    "get_failed_payments": tools.get_failed_payments,
    "get_order": tools.get_order,
    "get_customer": tools.get_customer,
    "summarize_failures": tools.summarize_failures,
}

# Which hidden context each tool accepts (our code supplies these, not the model).
_ACCEPTS_NOW = {"get_failed_payments", "summarize_failures"}

_SCHEMA_BY_NAME = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}

_TYPES: dict[str, Callable[[Any], bool]] = {
    # bool is a subclass of int in Python; `true` must not pass as a page size.
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
}


class ToolArgumentError(ValueError):
    """The model sent arguments that do not match the tool's schema."""


def _validate(name: str, args: Any) -> None:
    """Check `args` against the tool's JSON schema (the subset we use)."""
    if not isinstance(args, dict):
        raise ToolArgumentError("Arguments must be a JSON object, e.g. {\"order_id\": \"ORD-1001\"}.")
    schema = _SCHEMA_BY_NAME[name]
    props = schema["properties"]

    unknown = sorted(set(args) - set(props))
    if unknown:
        allowed = ", ".join(props) or "none"
        raise ToolArgumentError(f"Unknown argument(s) for {name}: {', '.join(unknown)}. "
                                f"Allowed: {allowed}.")
    missing = [k for k in schema["required"] if k not in args]
    if missing:
        raise ToolArgumentError(f"Missing required argument(s) for {name}: {', '.join(missing)}.")

    for key, value in args.items():
        spec = props[key]
        if not _TYPES[spec["type"]](value):
            raise ToolArgumentError(f"Argument {key} must be of type {spec['type']}, "
                                    f"got {type(value).__name__} {value!r}.")
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolArgumentError(f"Argument {key} must be >= {spec['minimum']}, got {value}.")
        if "maximum" in spec and value > spec["maximum"]:
            raise ToolArgumentError(f"Argument {key} must be <= {spec['maximum']}, got {value}.")


def _error(message: str) -> str:
    return json.dumps({"error": message})


def run_tool(name: str, arguments: str | None, *, db_path=None,
             now: datetime | None = None) -> str:
    """Run the tool the model asked for. Always returns a JSON string; never raises.

    `arguments` is the raw JSON string from the model's tool call. `db_path` and
    `now` are injected by our code (config and tests) and are never taken from
    the model.
    """
    try:
        if name not in _REGISTRY:
            return _error(f"Unknown tool {name!r}. Available tools: {', '.join(_REGISTRY)}.")

        if arguments is not None and not isinstance(arguments, str):
            return _error(f"Arguments for {name} must be a JSON string, "
                          f"got {type(arguments).__name__}.")
        try:
            # Some models send "" or null for a tool with no arguments.
            args = json.loads(arguments) if arguments and arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return _error(f"Arguments for {name} are not valid JSON ({exc}). "
                          "Send a JSON object.")

        _validate(name, args)

        hidden: dict[str, Any] = {"db_path": db_path}
        if name in _ACCEPTS_NOW:
            hidden["now"] = now
        result = _REGISTRY[name](**args, **hidden)

        if result is None:  # get_order / get_customer: record does not exist
            if name == "get_order":
                return _error(f"Order {tools.normalize_order_id(args['order_id'])} not found. "
                              "Check the ID, e.g. with get_failed_payments.")
            return _error(f"Customer {args['customer_id']} not found. Use a customer_id "
                          "returned by get_failed_payments or get_order.")

        return json.dumps(result, default=str)

    except ValueError as exc:  # ToolArgumentError, or a malformed order id
        return _error(str(exc))
    except sqlite3.OperationalError as exc:  # usually: the DB file is missing
        return _error(f"Merchant database unavailable ({exc}). "
                      "Run `python -m merchant_ops.seed_db` or set MERCHANT_DB.")
    except Exception as exc:  # last line of defence: the agent loop must keep running
        return _error(f"Tool {name} failed unexpectedly: {type(exc).__name__}: {exc}")
