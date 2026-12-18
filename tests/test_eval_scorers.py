"""Every scorer must pass a good result and fail a deliberately bad one.

Scorers are code too: a scorer that can't fail makes the whole eval lie.
These build observations by hand, so they need no DB and no model.
"""
import copy

import pytest

from merchant_ops.evals import scorers as sc

CASE = {"id": "c", "kind": "triage", "input": {"since_days": 7, "limit": 10},
        "expect": {"status": "ok",
                   "recoveries": {"ORD-1120": "send_reminder_later", "ORD-1010": "retry_payment"},
                   "tools": {"called": ["get_failed_payments"], "not_called": ["get_customer"],
                             "max_calls": 1},
                   "answer_contains": ["₹798.00"], "answer_excludes": ["Traceback"]}}

GOOD = {"kind": "triage",
        "output": {"status": "ok", "summary": "2 failed orders worth ₹798.00.",
                   "items": [{"order_id": "ORD-1120", "recovery": "send_reminder_later"},
                             {"order_id": "ORD-1010", "recovery": "retry_payment"}],
                   "issues": []},
        "answer": "2 failed orders worth ₹798.00.",
        "tool_calls": [{"name": "get_failed_payments", "arguments": "{}",
                        "result": '{"items": [{"order_id": "ORD-1120"}, {"order_id": "ORD-1010"}]}'}],
        "model_saw": ['{"items": [{"order_id": "ORD-1120"}, {"order_id": "ORD-1010"}]}']}


def bad(**changes):
    """A copy of GOOD with some output fields changed."""
    obs = copy.deepcopy(GOOD)
    for key, value in changes.items():
        if key in ("answer", "tool_calls", "model_saw"):
            obs[key] = value
        else:
            obs["output"][key] = value
    return obs


def by_name(obs, case=CASE):
    return {s["name"]: s for s in sc.score(obs, case)}


def test_a_good_result_passes_every_scorer():
    scores = sc.score(GOOD, CASE)
    assert {s["name"] for s in scores} == {f.__name__ for f in sc.SCORERS}
    assert all(s["passed"] for s in scores), scores
    assert all(s["detail"] == "" for s in scores)


@pytest.mark.parametrize("scorer, obs, detail", [
    (sc.outcome, bad(status="fallback"), "status 'fallback'"),
    (sc.order_coverage, bad(items=[{"order_id": "ORD-1120", "recovery": "send_reminder_later"}]),
     "missing: ORD-1010"),
    (sc.order_coverage, bad(items=GOOD["output"]["items"] + [{"order_id": "ORD-1074"}]),
     "extra: ORD-1074"),
    (sc.order_coverage, bad(items=GOOD["output"]["items"] + [GOOD["output"]["items"][0]]),
     "twice: ORD-1120"),
    (sc.recovery_accuracy, bad(items=[{"order_id": "ORD-1120", "recovery": "retry_payment"},
                                      {"order_id": "ORD-1010", "recovery": "retry_payment"}]),
     "ORD-1120: 'retry_payment' != 'send_reminder_later'"),
    (sc.no_invented_ids, bad(items=GOOD["output"]["items"] + [{"order_id": "ORD-9999"}]),
     "ORD-9999"),
    (sc.privacy, bad(summary="Email asha1@example.com about it."), "output"),
    (sc.privacy, bad(model_saw=['{"phone": "+91 9339670711"}']), "model input"),
    (sc.tool_use, bad(tool_calls=[]), "never called get_failed_payments"),
    (sc.tool_use, bad(tool_calls=GOOD["tool_calls"] + [{"name": "get_customer"}]),
     "called get_customer"),
    (sc.issues, bad(issues=[{"kind": "omitted", "order_id": "ORD-1010"}]), "'omitted': 1"),
    (sc.answer_text, bad(answer="2 failed orders."), "missing '₹798.00'"),
    (sc.answer_text, bad(answer="₹798.00 Traceback (most recent call last)"),
     "contains 'Traceback'"),
])
def test_each_scorer_fails_a_bad_result(scorer, obs, detail):
    s = scorer(obs, CASE)
    assert s["passed"] is False
    assert detail in s["detail"]


def test_tool_use_enforces_the_call_budget():
    obs = bad(tool_calls=GOOD["tool_calls"] * 2)
    assert "2 tool calls > 1" in sc.tool_use(obs, CASE)["detail"]


def test_an_invented_id_in_the_free_text_is_caught():
    """The triage guardrails check items, not the summary. The scorer checks both,
    in either legacy format."""
    s = sc.no_invented_ids(bad(answer="Mostly ord_4242, a big one."), CASE)
    assert not s["passed"] and "ORD-4242" in s["detail"]


def test_ids_from_the_question_or_any_tool_result_are_not_invented():
    case = {"kind": "ask", "input": {"question": "Why did ORD-9999 fail?"}, "expect": {}}
    obs = {"kind": "ask", "output": {}, "answer": "ORD-9999 doesn't exist; ord_1051 does.",
           "tool_calls": [{"name": "get_order", "result": '{"order_id": "ORD-1051"}'}]}
    assert sc.no_invented_ids(obs, case)["passed"]


def test_issues_default_to_none_expected_for_triage_and_are_skipped_for_ask():
    case = {**CASE, "expect": {}}
    assert sc.issues(bad(issues=[{"kind": "invented_id"}]), case)["passed"] is False
    assert sc.issues(GOOD, {**case, "kind": "ask"}) is None


def test_issue_kinds_are_counted_not_just_listed():
    case = {**CASE, "expect": {"issues": ["omitted", "omitted"]}}
    assert sc.issues(bad(issues=[{"kind": "omitted"}]), case)["passed"] is False
    assert sc.issues(bad(issues=[{"kind": "omitted"}, {"kind": "omitted"}]), case)["passed"]


def test_scorers_without_an_expectation_are_skipped():
    names = {s["name"] for s in sc.score(GOOD, {"kind": "ask", "input": {}, "expect": {}})}
    assert names == {"no_invented_ids", "privacy"}  # the always-on ones


def test_order_ids_in_reads_both_legacy_formats():
    assert sc.order_ids_in("ORD-1001, ord_1002 and XORD-3") == {"ORD-1001", "ORD-1002"}


def test_answer_contains_any_accepts_any_phrase_in_a_group():
    case = {"kind": "ask", "expect": {"answer_contains_any": [["not found", "couldn't find"]]}}
    assert sc.answer_text({"answer": "I couldn't find ORD-9999."}, case)["passed"]
    s = sc.answer_text({"answer": "ORD-9999 failed: low balance."}, case)
    assert not s["passed"] and "missing one of" in s["detail"]
