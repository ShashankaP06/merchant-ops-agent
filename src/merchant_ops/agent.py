"""The tool-calling agent loop, built by hand with no framework.

Each step sends the conversation plus TOOL_SCHEMAS to the model. The model
either answers in plain text (we stop) or asks for tool calls (we run every
call with `run_tool`, append the results and ask again). A step limit makes
an endless loop impossible by construction.

`client` is anything with `.chat(messages, tools=...)` returning an
OpenAI-style response: `LLMClient` in production, a scripted fake in tests.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

from merchant_ops.agent_tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = """\
You are a payments operations assistant for an Indian online merchant.
You help the merchant understand failed payments and the revenue they lost.

Rules:
- Use the tools to look up facts. Never guess order IDs, amounts, customers or totals.
- Amounts are in Indian rupees (INR). Show them with the ₹ symbol.
- If a tool returns an error you can fix (a wrong ID or argument), fix it and try again.
- Never show internal error text, commands, file paths or stack traces to the user.
  If the data is unavailable, say so briefly and suggest trying again later.
- Be concise. Answer the question that was asked.
"""

STEP_LIMIT_ANSWER = ("Step limit reached: I could not finish this request within {n} steps. "
                     "Try a narrower question.")


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict: ...


def _message(response: dict) -> dict:
    """The assistant message from an OpenAI-style response, or {} if malformed."""
    try:
        msg = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return {}
    return msg if isinstance(msg, dict) else {}


def run_agent(question: str, client: ChatClient, system_prompt: str = SYSTEM_PROMPT,
              max_steps: int = 8, *, db_path=None, now: datetime | None = None) -> dict:
    """Answer `question`, letting the model call tools for at most `max_steps` model calls.

    Returns {"answer", "steps", "tool_calls", "provider", "stop_reason"}:
    - steps: how many times the model was called,
    - tool_calls: a trace of {"step", "id", "name", "arguments", "result"} per call,
    - stop_reason: "answered" or "step_limit".

    `db_path` and `now` go straight to `run_tool`; the model never sees or sets them.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    trace: list[dict] = []
    provider = None

    for step in range(1, max_steps + 1):
        response = client.chat(messages, tools=TOOL_SCHEMAS)
        provider = response.get("_provider", provider)
        msg = _message(response)
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            return {"answer": (msg.get("content") or "").strip(), "steps": step,
                    "tool_calls": trace, "provider": provider, "stop_reason": "answered"}

        # The assistant message that asked for the tools must come before their
        # results, or providers reject the next request. We rebuild it with only
        # standard fields: some providers add extras (e.g. "reasoning") that others
        # refuse to accept back.
        messages.append({"role": "assistant", "content": msg.get("content"),
                         "tool_calls": tool_calls})

        for call in tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            arguments = fn.get("arguments")
            result = run_tool(name, arguments, db_path=db_path, now=now)
            messages.append({"role": "tool", "tool_call_id": call.get("id"),
                             "content": result})
            trace.append({"step": step, "id": call.get("id"), "name": name,
                          "arguments": arguments, "result": result})

    return {"answer": STEP_LIMIT_ANSWER.format(n=max_steps), "steps": max_steps,
            "tool_calls": trace, "provider": provider, "stop_reason": "step_limit"}
