"""The agent loop, driven by a scripted FakeLLM against a real seeded DB. No network."""
import copy
import json
from datetime import datetime

import pytest

from merchant_ops.agent import (EMPTY_ANSWER, LLM_UNAVAILABLE_ANSWER, STEP_LIMIT_ANSWER,
                                 SYSTEM_PROMPT, UNGROUNDED_ANSWER, WRAP_UP_PROMPT, run_agent)
from merchant_ops.agent_tools import AGENT_TOOL_SCHEMAS, SYSTEM_ERROR_MESSAGE
from merchant_ops.providers import AllProvidersFailed
from merchant_ops.seed_db import seed
from fakes import FakeLLM, answer, calls, tool_call

NOW = datetime(2026, 12, 1, 12, 0, 0)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


def run(question, llm, db, **kw):
    return run_agent(question, llm, db_path=db, now=NOW, **kw)


# ---- scenarios ----

def test_answer_with_no_tools(db):
    llm = FakeLLM(answer("Hello! Ask me about failed payments."))
    out = run("hi", llm, db)

    assert len(out.pop("run_id")) == 32  # every run gets a trace id (see test_tracing.py)
    assert out == {"answer": "Hello! Ask me about failed payments.", "steps": 1,
                   "tool_calls": [], "provider": "fake", "stop_reason": "answered",
                   "ungrounded_ids": []}
    sent = llm.requests[0]
    assert sent["messages"] == [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": "hi"}]
    assert sent["tools"] == AGENT_TOOL_SCHEMAS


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
    assert bodies[0]["tools"] == AGENT_TOOL_SCHEMAS
    assert bodies[1]["messages"][-1]["role"] == "tool"
    json.dumps(bodies[1])  # the whole request must still be JSON-serialisable


# ---- errors that are ours to fix (ticket #13, GitHub #21) ----

RAW_REASONS = "groq: HTTP 429 Too Many Requests; gemini: connection failed; ollama: not running"


def test_all_providers_down_returns_a_calm_answer(db, caplog):
    out = run("loss?", FakeLLM(AllProvidersFailed(RAW_REASONS)), db)

    out.pop("run_id")
    assert out == {"answer": LLM_UNAVAILABLE_ANSWER, "steps": 1, "tool_calls": [],
                   "provider": None, "stop_reason": "llm_unavailable", "ungrounded_ids": []}
    for leak in ("groq", "gemini", "ollama", "429"):
        assert leak not in json.dumps(out)
    assert RAW_REASONS in caplog.text  # the developer still gets every reason


def test_providers_failing_mid_run_keep_the_trace(db):
    llm = FakeLLM(calls(tool_call("t1", "summarize_failures", {"since_days": 30})),
                  AllProvidersFailed(RAW_REASONS))
    out = run("loss?", llm, db)

    assert out["stop_reason"] == "llm_unavailable"
    assert out["answer"] == LLM_UNAVAILABLE_ANSWER
    assert out["steps"] == 2 and out["provider"] == "fake"
    assert [c["name"] for c in out["tool_calls"]] == ["summarize_failures"]


def test_providers_failing_on_the_wrap_up_call(db):
    tc = calls(tool_call("t1", "summarize_failures", {"since_days": 30}))
    out = run("loss?", FakeLLM(tc, AllProvidersFailed(RAW_REASONS)), db, max_steps=1)
    assert out["stop_reason"] == "llm_unavailable" and out["steps"] == 2


def test_other_client_errors_still_raise(db):
    """Only a provider outage is expected; a bug in our code must stay loud."""
    with pytest.raises(TypeError):
        run("hi", FakeLLM(TypeError("bug")), db)


def test_missing_db_never_reaches_the_model_or_the_answer(tmp_path):
    """The model only ever sees the calm text, so even a model that parrots tool
    output word for word cannot show a merchant a command or a path."""
    class Parrot(FakeLLM):
        def chat(self, messages, tools=None):
            if messages[-1]["role"] == "tool":
                self.responses = [answer(messages[-1]["content"])]
            return super().chat(messages, tools)

    llm = Parrot(calls(tool_call("t1", "summarize_failures", {"since_days": 30})))
    out = run_agent("loss?", llm, db_path=tmp_path / "nope.db", now=NOW)

    sent = json.dumps(llm.requests)
    for leak in ("seed_db", "MERCHANT_DB", str(tmp_path), "unable to open"):
        assert leak not in sent and leak not in out["answer"]
    assert SYSTEM_ERROR_MESSAGE in out["answer"]


# ---- grounding: order IDs in answers (ticket #22, GitHub #43) ----

def test_answer_naming_an_order_no_tool_returned_is_not_shown(db, caplog):
    llm = FakeLLM(calls(tool_call("c1", "summarize_failures", {"since_days": 30})),
                  answer("Most of the loss is ORD-1999, ₹52,000."))
    out = run("How much did we lose?", llm, db)

    assert out["answer"] == UNGROUNDED_ANSWER
    assert out["stop_reason"] == "ungrounded"
    assert out["ungrounded_ids"] == ["ORD-1999"]
    assert "ORD-1999" in caplog.text  # the developer can see what was hidden


@pytest.mark.parametrize("question, text", [
    ("Why did ord_1120 fail?", "ORD-1120 failed: insufficient funds."),  # other spelling
    ("Why did ORD-9999 fail?", "I couldn't find order ORD-9999."),       # from the question
])
def test_order_ids_from_the_question_or_tools_are_fine(db, question, text):
    llm = FakeLLM(calls(tool_call("c1", "get_order", {"order_id": question.split()[2]})),
                  answer(text))
    out = run(question, llm, db)
    assert (out["answer"], out["stop_reason"], out["ungrounded_ids"]) == (text, "answered", [])


def test_amounts_in_free_answers_are_not_checked(db):
    # A computed figure (two reasons added up) is not a value any tool returned,
    # and is still a correct answer: run_agent only checks order IDs.
    llm = FakeLLM(calls(tool_call("c1", "summarize_failures", {"since_days": 30})),
                  answer("Together those two reasons cost ₹1,234.56."))
    assert run("loss?", llm, db)["stop_reason"] == "answered"


def test_triage_turns_the_order_id_check_off(db):
    llm = FakeLLM(answer("ORD-1999"))
    out = run("q", llm, db, check_order_ids=False)
    assert (out["answer"], out["stop_reason"]) == ("ORD-1999", "answered")
