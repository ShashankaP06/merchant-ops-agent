"""The tool-calling agent loop, built by hand with no framework.

Each step sends the conversation plus AGENT_TOOL_SCHEMAS (the read-only
tools) to the model. The model
either answers in plain text (we stop) or asks for tool calls (we run every
call with `run_tool`, append the results and ask again). A step limit makes
an endless loop impossible by construction.

`client` is anything with `.chat(messages, tools=...)` returning an
OpenAI-style response: `LLMClient` in production, a scripted fake in tests.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Protocol

from merchant_ops import grounding, tracing
from merchant_ops.agent_tools import AGENT_TOOL_SCHEMAS, AGENT_TOOLS, redact, run_tool
from merchant_ops.providers import AllProvidersFailed

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a payments operations assistant for an Indian online merchant.
You help the merchant understand failed payments and the revenue they lost.

Rules:
- Use the tools to look up facts. Never guess order IDs, amounts, customers or totals.
- Amounts are in Indian rupees (INR). Show them with the ₹ symbol.
- If a tool returns an error you can fix (a wrong ID or argument), fix it and try again.
- Never show internal error text, commands, file paths or stack traces to the user.
  If the data is unavailable, say so briefly and suggest trying again later.
- The user cannot reply to you: this is a single question, not a conversation.
  Never end with a question. If the request is ambiguous, make a reasonable
  assumption (e.g. the last 30 days), answer, and state the assumption in one line.
- Be concise. Answer the question that was asked.
"""

# Sent as a user turn once the step budget is spent, so the model wraps up with
# the data it already fetched instead of throwing it away.
WRAP_UP_PROMPT = ("You have reached the limit of lookups for this request. Do not call any "
                  "more tools. Answer the original question using only the results above, "
                  "and say briefly what you could not check.")

# Merchant-facing fallbacks: no engineering terms, always a next step.
STEP_LIMIT_ANSWER = ("Sorry, this question needed more lookups than I can do at once. "
                     "Try asking about a shorter time period or a single order.")
EMPTY_ANSWER = "Sorry, I couldn't put together an answer this time. Please try asking again."
LLM_UNAVAILABLE_ANSWER = ("The assistant is temporarily unavailable. "
                          "Please try again in a few minutes.")
UNGROUNDED_ANSWER = ("Sorry, I couldn't check every order in that answer against your data, "
                     "so I won't show it. Please try asking again, or ask about one order "
                     "at a time.")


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
              max_steps: int = 8, *, db_path=None, now: datetime | None = None,
              tracer: tracing.Tracer | None = None, check_order_ids: bool = True) -> dict:
    """Answer `question`, letting the model call tools for at most `max_steps` model calls.

    Returns {"answer", "steps", "tool_calls", "provider", "stop_reason", "ungrounded_ids",
    "run_id"}:
    - steps: how many times the model was called,
    - tool_calls: a trace of {"step", "id", "name", "arguments", "result"} per call,
      with emails and phone numbers masked (safe to log),
    - stop_reason: "answered", "empty_answer" (blank or malformed reply, so the
      answer is a fallback message), "step_limit" or "llm_unavailable" (every
      LLM provider failed: the raw reasons are logged, never returned, and the
      answer is a calm fallback message) or "ungrounded" (see below),
    - ungrounded_ids: order IDs the model's answer named that neither the
      question nor any tool result contains (empty when grounded),
    - run_id: the trace this run was recorded in (see tracing.py).

    Grounding (ticket #22): with `check_order_ids` (the default), an answer that
    names an order ID that is not in the question or in any tool result of this
    run is never shown. The merchant gets `UNGROUNDED_ANSWER` instead, and
    stop_reason is "ungrounded"; the IDs go to the log and the trace. Amounts
    are deliberately *not* checked here: free answers legitimately compute new
    figures (sums of a few reasons, differences between periods) that no tool
    returned, so an allow-list would throw away correct answers. Triage, whose
    numbers are fully known, checks amounts too (see `merchant_ops.grounding`).
    Triage passes `check_order_ids=False` because it validates its own JSON
    answer item by item.

    The model gets at most `max_steps` rounds with tools. If it is still asking
    for tools after that, it gets one final call told to answer with what it has,
    so there are at most `max_steps + 1` model calls and never an endless loop.

    `db_path` and `now` go straight to `run_tool`; the model never sees or sets them.

    `tracer` writes the run's spans (an `agent` span, a `chat` span per model
    call, a `tool` span per tool call). The default records them but writes
    nothing; inside a triage run they join that run's trace instead.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    with tracing.start_run(tracing.AGENT, tracer, **{
            tracing.OPERATION: "invoke_agent", "question": question,
            "max_steps": max_steps}) as span:
        result = _run(question, client, system_prompt, max_steps, db_path=db_path, now=now)
        result["ungrounded_ids"] = []
        if check_order_ids and result["stop_reason"] in ("answered", "step_limit"):
            result = _ground(question, result)
            if result["ungrounded_ids"]:
                span.set(ungrounded_ids=result["ungrounded_ids"])
        span.set(stop_reason=result["stop_reason"], steps=result["steps"],
                 **{tracing.PROVIDER: result["provider"]})
        if result["stop_reason"] == "llm_unavailable":
            span.fail("llm_unavailable")
        return {**result, "run_id": tracing.current_run_id()}


def _ground(question: str, result: dict) -> dict:
    """Replace an answer that names an order ID nothing in this run returned."""
    known = grounding.order_ids_in(question)
    for value in grounding.tool_results(result["tool_calls"]):
        known |= grounding.order_ids_in(value)
    bad = grounding.check_text(result["answer"], known_ids=known,
                               allowed_amounts=None)["order_ids"]
    if not bad:
        return result
    logger.warning("answer replaced: it named order ID(s) %s that no tool returned",
                   ", ".join(bad))
    return {**result, "answer": UNGROUNDED_ANSWER, "stop_reason": "ungrounded",
            "ungrounded_ids": bad}


def _run(question: str, client: ChatClient, system_prompt: str, max_steps: int, *,
         db_path, now: datetime | None) -> dict:
    """run_agent without the tracing wrapper."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    trace: list[dict] = []
    provider = None
    model_calls = 0

    def chat() -> dict:
        nonlocal model_calls, provider
        model_calls += 1
        with tracing.span(tracing.CHAT, **{tracing.OPERATION: "chat",
                                           "step": model_calls}) as span:
            response = client.chat(messages, tools=AGENT_TOOL_SCHEMAS)
            span.set(**tracing.response_attributes(response))
        provider = response.get("_provider", provider)
        return response

    try:
        return _loop(messages, trace, chat, max_steps, db_path=db_path, now=now)
    except AllProvidersFailed:
        # The message lists each provider's raw reason (HTTP codes, hosts): ours
        # to read in the log, not the merchant's. Keep the trace gathered so far.
        logger.exception("all LLM providers failed after %d model call(s)", model_calls)
        return {"answer": LLM_UNAVAILABLE_ANSWER, "steps": model_calls, "tool_calls": trace,
                "provider": provider, "stop_reason": "llm_unavailable"}


def _loop(messages: list[dict[str, Any]], trace: list[dict], chat, max_steps: int, *,
          db_path, now: datetime | None) -> dict:
    """The steps of `run_agent`. Fills `trace` in place, so a caller keeps it on failure."""
    provider = None
    for step in range(1, max_steps + 1):
        response = chat()
        provider = response.get("_provider", provider)
        msg = _message(response)
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            text = (msg.get("content") or "").strip()
            return {"answer": text or EMPTY_ANSWER, "steps": step, "tool_calls": trace,
                    "provider": provider,
                    "stop_reason": "answered" if text else "empty_answer"}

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
            with tracing.span(tracing.TOOL, **{
                    tracing.OPERATION: "execute_tool", tracing.TOOL_NAME: name,
                    tracing.TOOL_CALL_ID: call.get("id"), "step": step,
                    "arguments": arguments}) as span:
                result = run_tool(name, arguments, db_path=db_path, now=now,
                                  allowed=AGENT_TOOLS)
                outcome = _tool_outcome(result)
                span.set(outcome=outcome, result_chars=len(result))
                if outcome == "system_error":
                    span.fail("tool_system_error")
            messages.append({"role": "tool", "tool_call_id": call.get("id"),
                             "content": result})
            # Traces get logged and stored, so scrub them too (see docs/privacy.md).
            trace.append({"step": step, "id": call.get("id"), "name": name,
                          "arguments": redact(arguments), "result": redact(result)})

    # Budget spent: one wrap-up call. Tools stay declared because some providers
    # reject a history containing tool calls when no tools are declared; any tool
    # calls in this reply are ignored.
    messages.append({"role": "user", "content": WRAP_UP_PROMPT})
    response = chat()
    provider = response.get("_provider", provider)
    msg = _message(response)
    text = "" if msg.get("tool_calls") else (msg.get("content") or "").strip()
    return {"answer": text or STEP_LIMIT_ANSWER, "steps": max_steps + 1,
            "tool_calls": trace, "provider": provider, "stop_reason": "step_limit"}


def _tool_outcome(result: str) -> str:
    """ok, user_error (the model can fix it) or system_error (we must), from run_tool's JSON."""
    try:
        data = json.loads(result)
    except ValueError:
        return "ok"
    if isinstance(data, dict) and "error" in data:
        return "system_error" if data.get("kind") == "system" else "user_error"
    return "ok"


def main(argv: list[str] | None = None) -> int:
    """CLI: `python -m merchant_ops.agent triage --since-days 30` (real providers from .env)."""
    import argparse
    import sys

    from merchant_ops.providers import LLMClient
    from merchant_ops.triage import triage_failed_payments  # triage imports this module

    parser = argparse.ArgumentParser(prog="python -m merchant_ops.agent")
    sub = parser.add_subparsers(dest="command", required=True)
    tri = sub.add_parser("triage", help="Suggest a recovery step for each failed payment.")
    tri.add_argument("--since-days", type=int, default=30, help="Look-back window (1-365).")
    tri.add_argument("--limit", type=int, default=10, help="Max orders to triage (1-50).")
    args = parser.parse_args(argv)

    if not 1 <= args.since_days <= 365:
        parser.error("--since-days must be between 1 and 365")
    if not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50")

    # Developer details (raw provider reasons, tracebacks) go to stderr through
    # logging; stdout carries only the merchant-safe result.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")

    tracer = tracing.Tracer()
    result = triage_failed_payments(LLMClient(), since_days=args.since_days,
                                    limit=args.limit, tracer=tracer)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Trace: python -m merchant_ops.traces show {result['run']['run_id']} "
          f"(file: {tracer.path})", file=sys.stderr)
    if result["status"] == "error":
        return 2 if result["run"]["stop_reason"] == "llm_unavailable" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
