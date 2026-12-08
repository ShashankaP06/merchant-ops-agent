"""MCP server exposing the read-only merchant connector.

Run it over stdio:

    python -m merchant_ops.mcp_server

Any MCP client (Claude Desktop, Claude Code, Cursor, the MCP Inspector, or our
own agent in Week 2) can then call the four tools below. The docstrings are
what the model reads when it decides which tool to use, so they are written
for the model, not for humans.

Tools never return None. When a record is missing, an ID is malformed or the
database has not been seeded, they return {"error": "..."} with a message the
model can act on (retry with another ID, tell the user, and so on).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from functools import wraps
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from merchant_ops import tools

INSTRUCTIONS = """\
Read-only access to an Indian D2C merchant's orders, payments and customers.
All amounts are in INR. Order IDs look like ORD-1001 (ord_1001 is also accepted).
Start with summarize_failures for totals and the top failure reasons, use
get_failed_payments to list the affected orders, then get_order and get_customer
for detail on one order or customer. Nothing here can change data.
If a tool returns {"error": ...}, read the message: do not guess the data.
"""

mcp = MCPServer(name="merchant-ops", instructions=INSTRUCTIONS)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                            idempotentHint=True, openWorldHint=False)


def _safe(fn: Callable[..., dict]) -> Callable[..., dict]:
    """Turn expected failures into {"error": ...} so the model gets a usable answer."""
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:  # bad input, e.g. an unrecognised order id
            return {"error": str(exc)}
        except sqlite3.OperationalError as exc:  # usually: DB file missing
            return {"error": f"Merchant database unavailable ({exc}). "
                             "Run `python -m merchant_ops.seed_db` or set MERCHANT_DB."}
    return wrapper


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_failed_payments(since_days: int = 30, limit: int = 20, offset: int = 0) -> dict:
    """List orders whose most recent payment attempt FAILED in the last `since_days` days,
    newest first. Orders that failed and later succeeded on retry are excluded, so every
    item is revenue currently lost.

    Paginated: `limit` is capped at 50. The response has `total`, `limit`, `offset` and
    `items`; fetch the next page with offset += limit while offset < total.
    Each item: order_id, customer_id, amount_inr, failure_reason (INSUFFICIENT_FUNDS,
    BANK_TIMEOUT, CARD_EXPIRED, UPI_PIN_INCORRECT, OTHER or UNKNOWN), attempts,
    last_attempt_at (ISO 8601).

    For totals or "top reason" questions use summarize_failures instead: it covers all
    pages in one call.
    """
    if since_days < 1:
        return {"error": "since_days must be at least 1."}
    return tools.get_failed_payments(since_days=since_days, limit=limit, offset=offset)


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_order(order_id: str) -> dict:
    """Get one order and its full payment-attempt history, oldest attempt first.

    `order_id` accepts either format, e.g. "ORD-1001" or "ord_1001".
    Returns order_id, customer_id, amount_inr, created_at and payments (each with
    payment_id, status FAILED/SUCCESS/UNKNOWN, failure_reason, attempted_at).
    Returns {"error": ...} if the ID is malformed or no such order exists.
    """
    order = tools.get_order(order_id)
    if order is None:
        return {"error": f"Order {tools.normalize_order_id(order_id)} not found."}
    return order


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_customer(customer_id: int) -> dict:
    """Get a customer's profile by numeric customer_id (as returned by get_failed_payments
    or get_order).

    Duplicate records for the same person (same name ignoring case, same phone) are
    merged: the response has the canonical customer_id, name, all known emails, phone,
    and duplicate_record_ids. Returns {"error": ...} if no such customer exists.
    """
    customer = tools.get_customer(customer_id)
    if customer is None:
        return {"error": f"Customer {customer_id} not found."}
    return customer


@mcp.tool(annotations=READ_ONLY)
@_safe
def summarize_failures(since_days: int = 30) -> dict:
    """Summarise revenue lost to failed payments in the last `since_days` days.

    Returns failed_orders, total_inr, and by_reason: {reason: {count, amount_inr}},
    sorted by amount lost, largest first (so the first key is the top reason).
    Covers every failed order, not one page. Use this for "how much did we lose" and
    "what is the top reason" questions.
    """
    if since_days < 1:
        return {"error": "since_days must be at least 1."}
    return tools.summarize_failures(since_days=since_days)


def main() -> None:
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
