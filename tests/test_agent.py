"""The agent loop, driven by a scripted FakeLLM against a real seeded DB. No network."""
import copy
import json
from datetime import datetime

import pytest

from merchant_ops.agent import (EMPTY_ANSWER, STEP_LIMIT_ANSWER, SYSTEM_PROMPT, WRAP_UP_PROMPT,
                                 run_agent)
from merchant_ops.agent_tools import TOOL_SCHEMAS
from merchant_ops.seed_db import seed

NOW = datetime(2026, 12, 1, 12, 0, 0)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


# ---- the fake ----

class FakeLLM:
    """Returns scripted OpenAI-style responses in order and records every request.

    It only needs `chat()`: run_agent accepts anything with that method (duck typing),
    the same idea as the fake `transport` in test_providers.py.
    """

    def __init__(self, *responses, provider="fake"):
        self.responses = list(responses)
        self.provider = provider
        self.requests: list[dict] = []

    def chat(self, messages, tools=None):
        # Deep copy: the loop keeps appending to the same list, and we want to
        # see exactly what the model was sent at each step.
        self.requests.append({"messages": copy.deepcopy(messages), "tools": tools})
        if not self.responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        return {**self.responses.pop(0), "_provider": self.provider}


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def tool_call(id_, name, args):
    """args is a dict for readability; the wire format is a JSON string."""
    return {"id": id_, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def calls(*tcs, content=None):
    return {"choices": [{"message": {"role": "assistant", "content": content,
                                     "tool_calls": list(tcs)}}]}


def run(question, llm, db, **kw):
    return run_agent(question, llm, db_path=db, now=NOW, **kw)


# ---- scenarios ----

def test_answer_with_no_tools(db):
    llm = FakeLLM(answer("Hello! Ask me about failed payments."))
    out = run("hi", llm, db)

    assert out == {"answer": "Hello! Ask me about failed payments.", "steps": 1,
                   "tool_calls": [], "provider": "fake", "stop_reason": "answered"}
    sent = llm.requests[0]
    assert sent["messages"] == [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": "hi"}]
    assert sent["tools"] == TOOL_SCHEMAS


def test_one_tool_call_then_answer(db):
    llm = FakeLLM(calls(tool_call("call_1", "summarize_failures", {"since_days": 30})),
                  answer("You lost ₹18,463.48 across 19 orders."))
    out = run("How much did we lose this month?", llm, db)

    assert out["answer"] == "You lost ₹18,463.48 across 19 orders."
    assert out["steps"] == 2
    assert out["stop_reason"] == "answered"
    [trace] = out["tool_calls"]
    assert trace["name"] == "summarize_failures"
    assert json.loads(trace["arguments"]) == {"since_days": 30}
    assert json.loads(trace["result"])["total_inr"] == 18463.48

    # The real tool result reached the model's second request, right after the
    # assistant message that asked for it.
    second = llm.requests[1]["messages"]
    assistant, tool_msg = second[-2], second[-1]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    result = json.loads(tool_msg["content"])
    assert result["failed_orders"] == 19
    assert result["total_inr"] == 18463.48


def test_two_tool_calls_in_one_turn(db):
    llm = FakeLLM(calls(tool_call("a", "get_order", {"order_id": "ORD-1120"}),
                        tool_call("b", "get_customer", {"customer_id": 22})),
                  answer("ORD-1120 failed 3 times for customer 22."))
    out = run("Tell me about ORD-1120 and its customer", llm, db)

    assert out["steps"] == 2
    assert [t["name"] for t in out["tool_calls"]] == ["get_order", "get_customer"]

    msgs = llm.requests[1]["messages"]
    # system, user, ONE assistant message with both calls, then one tool message each.
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "tool"]
    assert len(msgs[2]["tool_calls"]) == 2
    assert [m["tool_call_id"] for m in msgs[3:]] == ["a", "b"]
    assert json.loads(msgs[3]["content"])["order_id"] == "ORD-1120"
    assert json.loads(msgs[4]["content"])["customer_id"] == 22


def test_unknown_tool_returns_error_and_model_recovers(db):
    llm = FakeLLM(calls(tool_call("x", "refund_order", {"order_id": "ORD-1120"})),
                  calls(tool_call("y", "get_order", {"order_id": "ORD-1120"})),
                  answer("I can't refund, but ORD-1120 is ₹499.00."))
    out = run("Refund ORD-1120", llm, db)

    assert out["stop_reason"] == "answered"
    assert out["steps"] == 3
    first, second = out["tool_calls"]
    err = json.loads(first["result"])
    assert "Unknown tool 'refund_order'" in err["error"]
    assert "get_order" in err["error"]  # tells the model what it can use instead
    assert json.loads(second["result"])["order_id"] == "ORD-1120"

    # The error really reached the model, so it could change course.
    tool_msg = llm.requests[1]["messages"][-1]
    assert tool_msg["tool_call_id"] == "x"
    assert "error" in json.loads(tool_msg["content"])


def test_bad_arguments_return_error_not_crash(db):
    llm = FakeLLM(calls(tool_call("x", "get_customer", {"customer_id": "seven"})),
                  answer("I assumed you meant customer 7: ..."))
    out = run("who is customer seven", llm, db)
    assert "must be of type integer" in json.loads(out["tool_calls"][0]["result"])["error"]
    assert out["stop_reason"] == "answered"


def test_max_steps_stops_a_model_that_never_stops(db):
    forever = [calls(tool_call(f"c{i}", "summarize_failures", {})) for i in range(10)]
    llm = FakeLLM(*forever)
    out = run("loop", llm, db, max_steps=3)

    assert out["stop_reason"] == "step_limit"
    assert len(out["tool_calls"]) == 3     # 3 tool rounds ran...
    assert len(llm.requests) == 4          # ...plus exactly one wrap-up call, then stop
    assert out["steps"] == 4
    # The wrap-up still calls tools, so it's ignored and the merchant gets a fallback.
    assert out["answer"] == STEP_LIMIT_ANSWER
    assert "step limit" not in out["answer"].lower()
    assert out["provider"] == "fake"


def test_step_limit_wraps_up_with_data_already_fetched(db):
    llm = FakeLLM(calls(tool_call("a", "summarize_failures", {"since_days": 30})),
                  calls(tool_call("b", "get_failed_payments", {"offset": 20})),
                  answer("You lost ₹18,463.48 across 19 orders; I couldn't list them all."))
    out = run("loss and all orders?", llm, db, max_steps=2)

    assert out["stop_reason"] == "step_limit"
    assert out["answer"].startswith("You lost ₹18,463.48")
    wrap_up = llm.requests[2]["messages"]
    assert wrap_up[-1] == {"role": "user", "content": WRAP_UP_PROMPT}
    # The fetched data is still in the conversation the model wraps up from.
    assert json.loads(wrap_up[3]["content"])["total_inr"] == 18463.48


def test_max_steps_must_be_positive(db):
    with pytest.raises(ValueError):
        run("hi", FakeLLM(), db, max_steps=0)


def test_assistant_message_is_rebuilt_without_provider_extras(db):
    # Some providers return extra fields (e.g. "reasoning") that others reject if sent back.
    reply = calls(tool_call("a", "summarize_failures", {}))
    reply["choices"][0]["message"]["reasoning"] = "thinking..."
    llm = FakeLLM(reply, answer("done"))
    run("q", llm, db)
    assistant = llm.requests[1]["messages"][2]
    assert set(assistant) == {"role", "content", "tool_calls"}


def test_empty_tool_calls_list_counts_as_an_answer(db):
    llm = FakeLLM(calls(content="All good."))  # tool_calls: []
    out = run("q", llm, db)
    assert out["answer"] == "All good."
    assert out["stop_reason"] == "answered"


@pytest.mark.parametrize("response", [
    answer(""),
    answer("   "),
    {"choices": [{"message": {"role": "assistant", "content": None}}]},
    {"choices": []},
    {"error": {"message": "weird 200 body"}},
], ids=["empty", "whitespace", "null", "no-choices", "no-message"])
def test_blank_or_malformed_reply_gets_fallback_not_empty_string(db, response):
    out = run("q", FakeLLM(response), db)
    assert out["answer"] == EMPTY_ANSWER
    assert out["stop_reason"] == "empty_answer"  # logs must not say all went fine


def test_system_prompt_says_assume_instead_of_asking():
    # v1 is single-shot (decided in the review of #22): the merchant can't answer a question.
    text = SYSTEM_PROMPT.lower()
    assert "never end with a question" in text
    assert "state the assumption" in text


def test_system_prompt_forbids_leaking_internals():
    # Groundwork for ticket #13 (GitHub #21): the model is told not to repeat dev errors.
    text = SYSTEM_PROMPT.lower()
    assert "never show internal error text" in text
    assert "file paths" in text


def test_works_with_real_llm_client_and_fake_transport(db):
    """End to end through LLMClient: proves the loop speaks the real wire format."""
    from merchant_ops.providers import LLMClient, Provider

    replies = [calls(tool_call("t1", "summarize_failures", {"since_days": 30})),
               answer("₹18,463.48 lost.")]
    bodies = []

    def transport(url, headers, body, timeout):
        bodies.append(copy.deepcopy(body))
        return 200, replies.pop(0)

    client = LLMClient(providers=[Provider("groq", "https://x", "m", "key")],
                       transport=transport, sleep=lambda s: None)
    out = run("loss?", client, db)

    assert out["answer"] == "₹18,463.48 lost."
    assert out["provider"] == "groq"
    assert bodies[0]["tools"] == TOOL_SCHEMAS
    assert bodies[1]["messages"][-1]["role"] == "tool"
    json.dumps(bodies[1])  # the whole request must still be JSON-serialisable
