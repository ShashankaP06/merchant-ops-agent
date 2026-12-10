"""MCP server exposing the merchant connector: read the data, propose recoveries.

Run it over stdio:

    python -m merchant_ops.mcp_server

Any MCP client (Claude Desktop, Claude Code, Cursor, the MCP Inspector) can
then call the six tools below: five read-only tools, and `propose_recovery`,
which adds a *pending* proposal to our own actions store (ticket #17, GitHub
issue #30). There is no tool to approve, reject or send: approval is a person
running the ops CLI, and this module never imports that code.
`tests/test_write_boundary.py` fails if that changes.

One source of truth (ticket #12, GitHub issue #20): this module is a thin
adapter over `agent_tools`. Tool descriptions and parameter limits come from
`agent_tools.TOOL_SCHEMAS`, and every call goes through `agent_tools.run_tool`,
so validation, error messages and the privacy filter (`model_view`, see
docs/privacy.md) are the same here as in our own agent. Change a tool there,
not here. `tests/test_tool_contract.py` fails if the two ever drift.

Tools never return None. When a record is missing or an ID is malformed, they
return {"error": "...", "kind": "user"} with a message the model can act on
(retry with another ID, and so on). When the problem is ours (database not
seeded, a bug) they return {"error": "...", "kind": "system"} with a fixed,
calm message, and the details go to this server's log on stderr.
"""

from __future__ import annotations

import json
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from merchant_ops.agent_tools import TOOL_SCHEMAS, run_tool

INSTRUCTIONS = """\
Access to an Indian D2C merchant's orders, payments and customers.
All amounts are in INR. Order IDs look like ORD-1001 (ord_1001 is also accepted).
Start with summarize_failures for totals and the top failure reasons, use
get_failed_payments to list the affected orders, then get_order and get_customer
for detail on one order or customer.
propose_recovery suggests the playbook's recovery step for a failed order. It only
creates a PENDING proposal: a person on the merchant's team approves or rejects
it, and nothing here can approve or send a message. list_pending_actions shows
what is waiting. The merchant's own data can never be changed.
If a tool returns {"error": ...}, read the message: do not guess the data.
"""

mcp = MCPServer(name="merchant-ops", instructions=INSTRUCTIONS)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                            idempotentHint=True, openWorldHint=False)
# Writes (one pending proposal in our store), but never deletes or overwrites,
# and the same order gives back the same proposal. Hints for clients only: the
# real guarantee is that approve/send are not reachable from this server.
PROPOSE = ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                          idempotentHint=True, openWorldHint=False)


_DESCRIPTIONS = {s["function"]["name"]: s["function"]["description"] for s in TOOL_SCHEMAS}
_PARAMS = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in TOOL_SCHEMAS}


def _arg(tool: str, param: str) -> Field:
    """A pydantic Field built from the agent schema, so MCP advertises the same limits."""
    spec = _PARAMS[tool][param]
    # strict: "5" or true is a wrong type, as in run_tool, not quietly turned into 5 or 1.
    return Field(strict=True, ge=spec.get("minimum"), le=spec.get("maximum"),
                 description=spec.get("description"))


def _tool(name: str, annotations: ToolAnnotations = READ_ONLY):
    return mcp.tool(name=name, description=_DESCRIPTIONS[name], annotations=annotations)


def _run(name: str, **args) -> dict:
    """Every MCP call goes through the agent's dispatcher: one validator, one set of errors."""
    return json.loads(run_tool(name, json.dumps(args)))


@_tool("get_failed_payments")
def get_failed_payments(
    since_days: Annotated[int, _arg("get_failed_payments", "since_days")] = 30,
    limit: Annotated[int, _arg("get_failed_payments", "limit")] = 20,
    offset: Annotated[int, _arg("get_failed_payments", "offset")] = 0,
) -> dict:
    return _run("get_failed_payments", since_days=since_days, limit=limit, offset=offset)


@_tool("get_order")
def get_order(order_id: Annotated[str, _arg("get_order", "order_id")]) -> dict:
    return _run("get_order", order_id=order_id)


@_tool("get_customer")
def get_customer(customer_id: Annotated[int, _arg("get_customer", "customer_id")]) -> dict:
    return _run("get_customer", customer_id=customer_id)


@_tool("summarize_failures")
def summarize_failures(
    since_days: Annotated[int, _arg("summarize_failures", "since_days")] = 30,
) -> dict:
    return _run("summarize_failures", since_days=since_days)


@_tool("list_pending_actions")
def list_pending_actions(
    limit: Annotated[int, _arg("list_pending_actions", "limit")] = 20,
) -> dict:
    return _run("list_pending_actions", limit=limit)


@_tool("propose_recovery", annotations=PROPOSE)
def propose_recovery(order_id: Annotated[str, _arg("propose_recovery", "order_id")]) -> dict:
    return _run("propose_recovery", order_id=order_id)


def main() -> None:
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
