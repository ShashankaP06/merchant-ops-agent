"""Triage: the model's output is validated against what the tools really returned. No network."""
import json
from datetime import datetime

import pytest

from merchant_ops import agent, tools
from merchant_ops.seed_db import seed
from merchant_ops.triage import (PLAYBOOK, RECOVERY_ACTIONS, TRIAGE_PROMPT, UNAVAILABLE,
                                 _item, parse_json_answer, triage_failed_payments)
from fakes import FakeLLM, answer, calls, tool_call

NOW = datetime(2026, 12, 1, 12, 0, 0)

# The 3 newest failed orders in the seeded DB at NOW.
TOP3 = {"ORD-1120": "INSUFFICIENT_FUNDS", "ORD-1010": "BANK_TIMEOUT",
        "ORD-1074": "UPI_PIN_INCORRECT"}


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


def fetch(limit=3, since_days=30):
    return calls(tool_call("f1", "get_failed_payments", {"since_days": since_days, "limit": limit}))


def triage_json(items, summary="3 failed orders worth ₹2,097.00."):
    return answer(json.dumps({"summary": summary, "items": items}))


def good_items():
    return [{"order_id": "ORD-1120", "recovery": "send_reminder_later", "rationale": "Low balance."},
            {"order_id": "ORD-1010", "recovery": "retry_payment", "rationale": "Bank timed out."},
            {"order_id": "ORD-1074", "recovery": "send_new_payment_link", "rationale": "Wrong PIN."}]


def run(llm, db, **kw):
    return triage_failed_payments(llm, db_path=db, now=NOW, **{"limit": 3, **kw})


# ---- the playbook is data ----

def test_every_failure_reason_has_a_valid_recovery():
    reasons = set(tools._REASONS.values()) | {"OTHER", "UNKNOWN"}
    assert set(PLAYBOOK) == reasons
    assert set(PLAYBOOK.values()) <= set(RECOVERY_ACTIONS)


def test_card_expired_maps_to_update_card():
    # The seeded 30-day window has no CARD_EXPIRED order, so check the mapping directly.
    item = _item({"order_id": "ORD-1", "customer_id": 1, "amount_inr": 10.0,
                  "failure_reason": "CARD_EXPIRED"}, "")
    assert item["recovery"] == "ask_update_card"
    assert item["rationale"] == RECOVERY_ACTIONS["ask_update_card"]


def test_prompt_lists_the_playbook_and_keeps_customer_data_out():
    for reason, action in PLAYBOOK.items():
        assert f"{reason} -> {action}" in TRIAGE_PROMPT
    assert "Do not call get_customer" in TRIAGE_PROMPT


# ---- valid output ----

def test_valid_output_parses_with_facts_from_tools(db):
    llm = FakeLLM(fetch(), triage_json(good_items()))
    out = run(llm, db)

    assert out["status"] == "ok"
    assert out["issues"] == []
    assert out["summary"] == "3 failed orders worth ₹2,097.00."
    assert [i["order_id"] for i in out["items"]] == list(TOP3)
    first = out["items"][0]
    assert first == {"order_id": "ORD-1120", "customer_id": 22, "amount_inr": 499.0,
                     "failure_reason": "INSUFFICIENT_FUNDS",
                     "last_attempt_at": "2026-11-29T01:15:00",
                     "recovery": "send_reminder_later", "rationale": "Low balance."}
    assert len(out["run"].pop("run_id")) == 32
    assert out["run"] == {"steps": 2, "stop_reason": "answered", "provider": "fake",
                          "tool_calls": 1}
    # The agent got the triage prompt and the exact window we asked for.
    sent = llm.requests[0]["messages"]
    assert sent[0]["content"] == TRIAGE_PROMPT
    assert "since_days=30" in sent[1]["content"] and "limit=3" in sent[1]["content"]


def test_amounts_and_reasons_come_from_tools_not_the_model(db):
    items = good_items()
    items[0] |= {"amount_inr": 99999.0, "failure_reason": "BANK_TIMEOUT", "customer_id": 1}
    out = run(FakeLLM(fetch(), triage_json(items)), db)
    first = out["items"][0]
    assert (first["amount_inr"], first["failure_reason"], first["customer_id"]) == \
        (499.0, "INSUFFICIENT_FUNDS", 22)


def test_json_in_a_code_fence_is_accepted(db):
    fenced = answer("Here you go:\n```json\n" + json.dumps({"summary": "s", "items": good_items()})
                    + "\n```")
    out = run(FakeLLM(fetch(), fenced), db)
    assert out["status"] == "ok"
    assert len(out["items"]) == 3


# ---- the model gets things wrong ----

def test_invented_order_id_is_caught_and_dropped(db):
    items = good_items() + [{"order_id": "ORD-1999", "recovery": "retry_payment",
                             "rationale": "Made up."}]
    out = run(FakeLLM(fetch(), triage_json(items)), db)

    assert "ORD-1999" not in [i["order_id"] for i in out["items"]]
    assert {"kind": "invented_id", "order_id": "ORD-1999",
            "problem": "order ID was not returned by any tool; dropped"} in out["issues"]


def test_real_order_not_from_the_failed_list_is_caught(db):
    # ORD-1001 exists, but the model only "knows" it from get_order: not a failed-list item.
    llm = FakeLLM(calls(tool_call("f1", "get_failed_payments", {"limit": 3}),
                        tool_call("o1", "get_order", {"order_id": "ORD-1001"})),
                  triage_json(good_items() + [{"order_id": "ORD-1001",
                                               "recovery": "retry_payment", "rationale": "x"}]))
    out = run(llm, db)
    assert "ORD-1001" not in [i["order_id"] for i in out["items"]]
    assert any(i.get("order_id") == "ORD-1001" for i in out["issues"])


def test_unknown_recovery_action_is_caught_and_replaced(db):
    items = good_items()
    items[1] = {"order_id": "ORD-1010", "recovery": "refund_customer",
                "rationale": "Refund them."}
    out = run(FakeLLM(fetch(), triage_json(items)), db)

    item = out["items"][1]
    assert item["recovery"] == "retry_payment"                     # playbook wins
    assert item["rationale"] == RECOVERY_ACTIONS["retry_payment"]  # model's argument dropped
    [issue] = out["issues"]
    assert issue["order_id"] == "ORD-1010"
    assert "unknown recovery action 'refund_customer'" in issue["problem"]
    assert all(i["recovery"] in RECOVERY_ACTIONS for i in out["items"])


def test_recovery_that_disagrees_with_playbook_is_overridden(db):
    items = good_items()
    items[0]["recovery"] = "flag_for_human"  # valid action, wrong for INSUFFICIENT_FUNDS
    out = run(FakeLLM(fetch(), triage_json(items)), db)
    assert out["items"][0]["recovery"] == "send_reminder_later"
    assert "does not match the playbook" in out["issues"][0]["problem"]


def test_omitted_and_duplicate_orders(db):
    items = [good_items()[0], good_items()[0]]  # ORD-1120 twice, the other two missing
    out = run(FakeLLM(fetch(), triage_json(items)), db)

    assert [i["order_id"] for i in out["items"]] == list(TOP3)
    problems = [i["problem"] for i in out["issues"]]
    assert problems.count("duplicate item; dropped") == 1
    assert problems.count("omitted by the model; added from the playbook") == 2


def test_never_more_items_than_limit(db):
    # The model fetched 10 orders even though we asked for 3.
    out = run(FakeLLM(fetch(limit=10), triage_json([])), db)
    assert len(out["items"]) == 3


# ---- unusable output ----

@pytest.mark.parametrize("reply", [
    answer("Sure! The top issue is bank timeouts."),  # prose, no JSON
    answer('{"summary": "s", "items": [ {"order_id": '),  # truncated JSON
    answer('{"summary": "only a summary"}'),  # no items list
    answer("[1, 2, 3]"),  # JSON, wrong shape
], ids=["prose", "truncated", "no-items", "not-an-object"])
def test_bad_json_falls_back_to_playbook(db, reply):
    out = run(FakeLLM(fetch(), reply), db)

    assert out["status"] == "fallback"
    assert [i["order_id"] for i in out["items"]] == list(TOP3)
    assert [i["recovery"] for i in out["items"]] == [PLAYBOOK[r] for r in TOP3.values()]
    assert out["summary"] == "3 failed orders worth ₹2,097.00 need a recovery step."
    assert out["issues"][0]["problem"].startswith("unusable model output")


def test_step_limit_falls_back_to_playbook(db):
    forever = [fetch()] * 10
    out = run(FakeLLM(*forever), db, max_steps=2)
    assert out["status"] == "fallback"
    assert out["run"]["stop_reason"] == "step_limit"
    assert len(out["items"]) == 3


def test_no_data_fetched_is_an_error_with_a_merchant_safe_message(db):
    out = run(FakeLLM(triage_json(good_items())), db)  # answered without calling any tool
    assert out["status"] == "error"
    assert out["items"] == []
    assert out["summary"] == UNAVAILABLE


def test_providers_down_before_any_data_is_an_error(db):
    from merchant_ops.providers import AllProvidersFailed
    out = run(FakeLLM(AllProvidersFailed("groq: HTTP 429")), db)
    assert out["status"] == "error" and out["summary"] == UNAVAILABLE
    assert out["run"]["stop_reason"] == "llm_unavailable"
    assert "LLM provider" in out["issues"][0]["problem"]
    assert "groq" not in json.dumps(out)


def test_providers_down_after_fetching_still_triages_from_the_playbook(db):
    """Tools decide facts and code decides recovery, so an outage after the fetch
    still gives the merchant a full answer, just without the model's wording."""
    from merchant_ops.providers import AllProvidersFailed
    out = run(FakeLLM(fetch(), AllProvidersFailed("groq: HTTP 429")), db)
    assert out["status"] == "fallback"
    assert out["run"]["stop_reason"] == "llm_unavailable"
    assert len(out["items"]) == 3


def test_parse_json_answer_rejects_text_without_json():
    with pytest.raises(ValueError):
        parse_json_answer("no json here")


# ---- CLI ----

def test_cli_prints_triage_json(tmp_path, monkeypatch, capsys):
    # The CLI uses the real clock, so seed relative to it.
    live_db = seed(tmp_path / "live.db")
    replies = [fetch(), triage_json(good_items())]

    class Client(FakeLLM):
        def __init__(self):
            super().__init__(*replies)

    monkeypatch.setattr("merchant_ops.providers.LLMClient", Client)
    monkeypatch.setenv("MERCHANT_DB", str(live_db))
    code = agent.main(["triage", "--since-days", "365", "--limit", "3"])

    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert len(out["items"]) == 3
    assert all(i["recovery"] in RECOVERY_ACTIONS for i in out["items"])


def test_cli_reports_all_providers_down(monkeypatch, capsys, caplog):
    from merchant_ops.providers import AllProvidersFailed

    class Down:
        def chat(self, messages, tools=None):
            raise AllProvidersFailed("groq: HTTP 429; gemini: connection failed")

    monkeypatch.setattr("merchant_ops.providers.LLMClient", Down)
    assert agent.main(["triage"]) == 2
    captured = capsys.readouterr()
    out = json.loads(captured.out)  # stdout: the merchant-safe result only
    assert out["status"] == "error" and out["summary"] == UNAVAILABLE
    assert out["run"]["stop_reason"] == "llm_unavailable"
    assert "groq" not in captured.out
    # The developer's details go to the log (stderr when run from a terminal).
    assert "groq: HTTP 429" in caplog.text


def test_cli_rejects_bad_window():
    with pytest.raises(SystemExit):
        agent.main(["triage", "--since-days", "0"])


# ---- found by the golden set (ticket #18) ----

def test_an_empty_window_is_good_news_not_an_error(db):
    """Before: zero failed orders looked the same as "no data fetched", so the
    merchant was told triage failed when there was simply nothing to do."""
    out = run(FakeLLM(fetch(since_days=1), triage_json([], summary="No failures today.")),
              db, since_days=1)
    assert out["status"] == "ok"
    assert out["items"] == [] and out["issues"] == []
    assert out["summary"] == "No failures today."


def test_an_empty_window_with_unusable_output_still_says_nothing_to_do(db):
    out = run(FakeLLM(fetch(since_days=1), answer("hmm")), db, since_days=1)
    assert out["status"] == "fallback"
    assert out["summary"].startswith("No failed payments")


def test_a_tool_error_is_not_mistaken_for_an_empty_list(db):
    bad_args = calls(tool_call("f1", "get_failed_payments", {"since_days": -5}))
    out = run(FakeLLM(bad_args, triage_json([])), db)
    assert out["status"] == "error"
    assert out["issues"][0]["kind"] == "no_data"


def test_every_issue_has_a_known_kind(db):
    from merchant_ops.triage import ISSUE_KINDS
    items = good_items()[:1] + [{"order_id": "ORD-1999", "recovery": "retry_payment"},
                                {"order_id": "ORD-1010", "recovery": "call_the_bank"},
                                "not an object"]
    out = run(FakeLLM(fetch(), triage_json(items)), db)
    kinds = [i["kind"] for i in out["issues"]]
    assert set(kinds) <= set(ISSUE_KINDS)
    assert {"invented_id", "unknown_recovery", "bad_item", "omitted"} <= set(kinds)


# ---- the summary is grounded in the tools (ticket #22, GitHub #43) ----

CODE_SUMMARY = "3 failed orders worth ₹2,097.00 need a recovery step."


@pytest.mark.parametrize("summary", [
    "3 failed orders worth ₹2,097 need a recovery step.",
    "Rs. 2097.00 is at risk across 3 orders; ord_1074 is the largest.",
    "Three payments failed, mostly for reasons the customer can fix.",
])
def test_grounded_summary_is_shown_as_written(db, summary):
    out = run(FakeLLM(fetch(), triage_json(good_items(), summary=summary)), db)
    assert out["status"] == "ok" and out["issues"] == []
    assert out["summary"] == summary


@pytest.mark.parametrize("summary, ids, amounts", [
    ("ORD-1999 failed 4 times; ₹2,097 at risk.", ["ORD-1999"], []),
    ("3 failed orders worth ₹52,000 need a recovery step.", [], ["₹52,000"]),
    ("About ₹2,100 is at risk.", [], ["₹2,100"]),
])
def test_ungrounded_summary_is_replaced_by_the_code_summary(db, summary, ids, amounts):
    out = run(FakeLLM(fetch(), triage_json(good_items(), summary=summary)), db)

    assert out["status"] == "ok"  # the items were fine; only the summary was replaced
    assert out["summary"] == CODE_SUMMARY
    [issue] = out["issues"]
    assert issue["kind"] == "ungrounded_summary"
    assert (issue["order_ids"], issue["amounts"]) == (ids, amounts)
    assert "replaced with the code summary" in issue["problem"]
    assert [i["order_id"] for i in out["items"]] == list(TOP3)


def test_summary_total_uses_the_shown_items_after_fixes(db):
    # The model skipped ORD-1074 and summed only the two orders it listed (₹798).
    # The merchant is shown all three (ORD-1074 is added back), so ₹798 matches
    # nothing they see: the code summary, with the full total, replaces it.
    items = good_items()[:2]
    out = run(FakeLLM(fetch(), triage_json(items, summary="₹798 at risk.")), db)
    assert out["summary"] == CODE_SUMMARY
    assert sorted(i["kind"] for i in out["issues"]) == ["omitted", "ungrounded_summary"]
