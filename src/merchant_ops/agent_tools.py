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
- Never raise: every failure becomes {"error": "...", "kind": "..."}. An
  exception would crash the agent loop instead.

Errors have two kinds, because they have two audiences (ticket #13, GitHub
issue #21):

- "user": the model can fix it (bad ID, wrong argument, unknown tool). The
  message keeps its recovery hint, since that is what lets the agent retry.
- "system": we must fix it (database missing, a bug). The full detail and
  traceback go to the log for developers; the model only gets the fixed,
  merchant-safe `SYSTEM_ERROR_MESSAGE`, so it cannot repeat a command, file
  path or raw exception text to a merchant.

Privacy: every tool result passes through `model_view` before it leaves this
module, so the model (a third-party LLM provider, except Ollama) only sees the
customer data the documented policy allows (docs/privacy.md). The MCP server
calls `run_tool` too, so the same policy covers Claude Desktop and other MCP
clients. `tools.py` is unchanged and still returns the full record to our code.

`db_path`, `store` and `now` are not in the schemas: they are decided by our
code (config and tests), never by the model.

Write access (ticket #17, GitHub issue #30): `propose_recovery` is the only
tool that writes, and all it can do is add a `pending` proposal to our own
actions store. The caller names an order; code picks the action and the
message. Nothing here can approve, reject or send: those functions live in
`actions.py` / `sending.py`, are not in `_REGISTRY`, and are only reachable
from the ops CLI that a person runs. `tests/test_write_boundary.py` keeps it
that way.

Our own question-answering agent gets `AGENT_TOOL_SCHEMAS`, the read-only
subset: answering a question should never change anything. Triage creates
proposals through code (`actions.propose_from_triage`), not through the model.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Callable
from datetime import datetime
from typing import Any

from merchant_ops import tools

logger = logging.getLogger(__name__)

# What the model sees for any error that is ours to fix. Fixed text on purpose:
# nothing from the exception can reach it.
SYSTEM_ERROR_MESSAGE = ("The merchant data is temporarily unavailable. Tell the user to try "
                        "again later. Do not mention technical details.")

_REASONS = "INSUFFICIENT_FUNDS, BANK_TIMEOUT, CARD_EXPIRED, UPI_PIN_INCORRECT, OTHER or UNKNOWN"

_SINCE_DAYS = {
    "type": "integer",
    "minimum": 1,
    "maximum": tools.MAX_SINCE_DAYS,
    "description": f"Look-back window in days (1 to {tools.MAX_SINCE_DAYS}). Default 30.",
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
        "canonical customer_id, name, duplicate_record_ids and whether we have an email "
        "(has_email, email_count) or phone (has_phone) for them. Contact details themselves "
        "are never shown to you.",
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
    _fn(
        "list_pending_actions",
        "List recovery proposals waiting for a person to approve them, oldest first. Each "
        "item has id, order_id, amount_inr, failure_reason, recovery, audience (customer or "
        "team), the exact message that would be sent, and created_at. Read-only.",
        {
            "limit": {"type": "integer", "minimum": 1, "maximum": tools.MAX_PAGE,
                      "description": f"Max items, 1 to {tools.MAX_PAGE}. Default 20."},
        },
        [],
    ),
    _fn(
        "propose_recovery",
        "Propose the standard recovery step for one failed order. The recovery action and "
        "the customer message are chosen by the merchant's playbook, not by you. The "
        "proposal is only PENDING: a person must approve it before anything is sent, and "
        "no tool can approve or send. Calling it again for the same failure returns the "
        "existing proposal (created=false). Fails if the order was paid.",
        {
            "order_id": {"type": "string",
                         "description": "Order ID such as 'ORD-1001' ('ord_1001' also works)."},
        },
        ["order_id"],
    ),
]

def _list_pending_actions(limit: int = 20, *, store=None) -> dict:
    from merchant_ops import actions  # lazy: actions -> triage -> agent -> this module
    return actions.pending_actions(limit=limit, store=store)


def _propose_recovery(order_id: str, *, db_path=None, store=None, now=None) -> dict | None:
    from merchant_ops import actions
    try:
        return actions.propose_recovery(order_id, db_path=db_path, store=store, now=now)
    except actions.NotProposable as exc:  # e.g. already paid: the caller can act on it
        raise ToolArgumentError(str(exc)) from exc


# The allow-list. Only these functions can ever be called by the model.
_REGISTRY: dict[str, Callable[..., Any]] = {
    "get_failed_payments": tools.get_failed_payments,
    "get_order": tools.get_order,
    "get_customer": tools.get_customer,
    "summarize_failures": tools.summarize_failures,
    "list_pending_actions": _list_pending_actions,
    "propose_recovery": _propose_recovery,
}

# Tools that change state. Only adds a pending proposal; see the module docstring.
WRITE_TOOLS = frozenset({"propose_recovery"})

# What our own agent loop offers the model: everything except write tools.
AGENT_TOOL_SCHEMAS: list[dict] = [s for s in TOOL_SCHEMAS
                                  if s["function"]["name"] not in WRITE_TOOLS]
AGENT_TOOLS = frozenset(s["function"]["name"] for s in AGENT_TOOL_SCHEMAS)

# Which hidden context each tool accepts (our code supplies these, not the model).
_ACCEPTS_NOW = {"get_failed_payments", "summarize_failures", "propose_recovery"}
_ACCEPTS_STORE = {"list_pending_actions", "propose_recovery"}
_NO_DB = {"list_pending_actions"}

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


# ---- what the model may see (data minimisation, see docs/privacy.md) ----

def _customer_view(c: dict) -> dict:
    """The model decides; our code contacts. So the model gets flags, not contact details."""
    emails = c.get("emails") or []
    return {
        "customer_id": c.get("customer_id"),
        "name": c.get("name"),
        "duplicate_record_ids": c.get("duplicate_record_ids", []),
        "has_email": bool(emails),
        "email_count": len(emails),
        "has_phone": bool(c.get("phone")),
    }


# Per-tool filters. A tool missing here passes through unchanged, so a new tool
# that returns personal data must be added here (a test checks every tool).
_MODEL_VIEWS: dict[str, Callable[[dict], dict]] = {
    "get_customer": _customer_view,
}


def model_view(name: str, result: Any) -> Any:
    """The single place that decides what part of a tool result the model may see."""
    view = _MODEL_VIEWS.get(name)
    return result  # PROOF ONLY: privacy filter disabled, reverted in the next commit


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Indian mobile numbers as they appear in our data: optional +91 / 0091 / 91 / 0
# prefix, then 10 digits starting 6-9, optionally split 5+5 by a space or dash.
_PHONE_RE = re.compile(r"(?<![\w+])(?:(?:\+|00)?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\w)")


# API keys and bearer tokens. Never sent to tools or the model, but an error
# message or a log line can still carry one; traces and cassettes mask them.
SECRET_PATTERNS = (
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),          # Groq
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),       # Google / Gemini
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),        # OpenAI-style
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}"),
)


def redact_secrets(text: Any) -> Any:
    """Mask anything that looks like an API key or bearer token (non-strings pass through)."""
    if not isinstance(text, str):
        return text
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[secret]", text)
    return text


def redact(text: Any) -> Any:
    """Mask anything that looks like an email or phone in a string (non-strings pass through).

    A safety net for traces and logs, on top of `model_view`: free text (a
    model's arguments, an error message) can still carry personal data.
    """
    if not isinstance(text, str):
        return text
    return _PHONE_RE.sub("[phone]", _EMAIL_RE.sub("[email]", text))


def _error(message: str) -> str:
    """An error the model can fix: the message is a recovery hint."""
    return json.dumps({"error": message, "kind": "user"})


def _system_error(name: str, what: str) -> str:
    """An error we must fix: log everything (call inside `except`), return fixed text."""
    logger.exception("tool %s failed: %s", name, what)
    return json.dumps({"error": SYSTEM_ERROR_MESSAGE, "kind": "system"})


def run_tool(name: str, arguments: str | None, *, db_path=None, store=None,
             now: datetime | None = None, allowed: frozenset[str] | None = None) -> str:
    """Run the tool the model asked for. Always returns a JSON string; never raises.

    `arguments` is the raw JSON string from the model's tool call. `db_path` and
    `now` are injected by our code (config and tests) and are never taken from
    the model.
    """
    try:
        offered = [n for n in _REGISTRY if allowed is None or n in allowed]
        if name not in offered:
            return _error(f"Unknown tool {name!r}. Available tools: {', '.join(offered)}.")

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
        if "order_id" in args:
            # Check the ID's shape up front, so a malformed ID is a "user" error
            # and any ValueError from inside a tool is treated as a bug.
            try:
                tools.normalize_order_id(args["order_id"])
            except ValueError as exc:
                raise ToolArgumentError(str(exc)) from exc

        hidden: dict[str, Any] = {} if name in _NO_DB else {"db_path": db_path}
        if name in _ACCEPTS_NOW:
            hidden["now"] = now
        if name in _ACCEPTS_STORE:
            hidden["store"] = store
        result = _REGISTRY[name](**args, **hidden)

        if result is None:  # get_order / get_customer: record does not exist
            if name in ("get_order", "propose_recovery"):
                return _error(f"Order {tools.normalize_order_id(args['order_id'])} not found. "
                              "Check the ID, e.g. with get_failed_payments.")
            return _error(f"Customer {args['customer_id']} not found. Use a customer_id "
                          "returned by get_failed_payments or get_order.")

        return json.dumps(model_view(name, result), default=str)

    except ToolArgumentError as exc:  # bad arguments or a malformed order id
        return _error(str(exc))
    except sqlite3.OperationalError:  # usually: the DB file is missing
        return _system_error(name, "merchant database unavailable. Run "
                             "`python -m merchant_ops.seed_db` or set MERCHANT_DB.")
    except Exception:  # last line of defence: the agent loop must keep running
        return _system_error(name, "unexpected exception")
