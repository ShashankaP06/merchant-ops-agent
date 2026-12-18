"""The golden-set runner and the scripted model. Offline: no keys, no network."""
import json
import logging

import pytest

from merchant_ops.evals import runner
from merchant_ops.evals.scripted import ScriptedModel, ScriptRanOut, triage_answer
from merchant_ops.providers import AllProvidersFailed
from merchant_ops.triage import ISSUE_KINDS

CASES = runner.load_cases()


@pytest.fixture(autouse=True)
def _quiet_agent_logs():
    # Outage cases log tracebacks on purpose.
    logging.getLogger("merchant_ops").setLevel(logging.CRITICAL)
    yield
    logging.getLogger("merchant_ops").setLevel(logging.NOTSET)


# ---- the golden set itself ----

def test_golden_set_is_a_useful_size_and_covers_both_kinds():
    assert 10 <= len(CASES) <= 30
    assert {c["kind"] for c in CASES} == {"triage", "ask"}


def test_every_case_says_why_it_exists():
    assert all(c.get("note") for c in CASES)


def test_expected_issue_kinds_exist():
    for c in CASES:
        assert set(c["expect"].get("issues", [])) <= set(ISSUE_KINDS), c["id"]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_case_passes(case):
    report = runner.run_all([case])
    result = report["cases"][0]
    assert result["result"] == "pass", json.dumps(result, indent=2, ensure_ascii=False)


def test_report_is_deterministic():
    # Latency is measured, so it is the one field allowed to differ.
    assert runner.stable(runner.run_all(CASES)) == runner.stable(runner.run_all(CASES))


def test_report_summary_counts_by_scorer():
    s = runner.run_all(CASES)["summary"]
    assert (s["cases"], s["passed"], s["failed"], s["errors"]) == (len(CASES), len(CASES), 0, 0)
    assert s["by_scorer"]["privacy"] == {"passed": len(CASES), "total": len(CASES)}


# ---- a wrong answer is a fail, a broken harness is an error ----

def _case(**overrides):
    case = {"id": "x", "kind": "triage", "input": {"since_days": 7, "limit": 10},
            "model": [{"call": "get_failed_payments", "args": {"since_days": 7, "limit": 10}},
                      {"triage": {}}],
            "expect": {"status": "ok", "recoveries": {"ORD-1120": "send_reminder_later"}}}
    return {**case, **overrides}


def test_a_wrong_expectation_fails_with_the_reason():
    result = runner.run_all([_case()])["cases"][0]
    assert result["result"] == "fail"
    failed = {s["name"]: s["detail"] for s in result["scores"] if not s["passed"]}
    assert "extra: ORD-1010" in failed["order_coverage"]


def test_a_script_that_runs_out_is_an_error_not_a_fail():
    result = runner.run_all([_case(model=[{"call": "get_failed_payments", "args": {}}])])["cases"][0]
    assert result["result"] == "error"
    assert "ScriptRanOut" in result["error"]
    assert result["scores"] == []


# ---- loading ----

@pytest.mark.parametrize("text, message", [
    ("{not json", "not valid JSON"),
    ('{"id": "a", "kind": "triage", "input": {}, "model": []}', "no 'expect'"),
    ('{"id": "a", "kind": "chat", "input": {}, "model": [], "expect": {}}', "kind must be"),
    ('{"id": "a", "kind": "ask", "input": {}, "model": [], "expect": {}}\n' * 2, "duplicate"),
])
def test_a_broken_golden_file_fails_loudly(tmp_path, text, message):
    path = tmp_path / "golden.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(runner.GoldenSetError, match=message):
        runner.load_cases(path)


# ---- the scripted model ----

FETCHED = [{"role": "assistant", "tool_calls": [
    {"id": "c1", "function": {"name": "get_failed_payments", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"items": [
        {"order_id": "ORD-1", "failure_reason": "BANK_TIMEOUT", "amount_inr": 100.0},
        {"order_id": "ORD-2", "failure_reason": "CARD_EXPIRED", "amount_inr": 50.5}]})}]


def test_triage_answer_follows_the_playbook_and_adds_scripted_mistakes():
    good = json.loads(triage_answer(FETCHED, {}))
    assert [(i["order_id"], i["recovery"]) for i in good["items"]] == [
        ("ORD-1", "retry_payment"), ("ORD-2", "ask_update_card")]
    assert good["summary"] == "2 failed orders worth ₹150.50 need a recovery step."

    messy = json.loads(triage_answer(FETCHED, {"invent": ["ORD-9"], "wrong": ["ORD-1"],
                                               "omit": ["ORD-2"]}))
    assert [(i["order_id"], i["recovery"]) for i in messy["items"]] == [
        ("ORD-1", "flag_for_human"), ("ORD-9", "retry_payment")]


def test_scripted_model_fills_say_templates_from_the_latest_tool_result():
    model = ScriptedModel([{"say": "{failed_orders} orders, ₹{total_inr:,.2f}, {missing}"}])
    msgs = [{"role": "assistant", "tool_calls": [{"id": "s", "function": {"name": "summarize_failures"}}]},
            {"role": "tool", "tool_call_id": "s", "content": '{"failed_orders": 3, "total_inr": 1234.5}'}]
    text = model.chat(msgs)["choices"][0]["message"]["content"]
    assert text == "3 orders, ₹1,234.50, <missing>"


def test_scripted_model_can_fail_and_runs_out_loudly():
    model = ScriptedModel([{"fail": "llm_unavailable"}])
    with pytest.raises(AllProvidersFailed):
        model.chat([])
    with pytest.raises(ScriptRanOut):
        model.chat([])


# ---- CLI ----

def test_cli_prints_a_scorecard_and_writes_the_report(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert runner.main(["--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert f"{len(CASES)} passed, 0 failed, 0 errors" in text
    assert "By scorer:" in text
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["passed"] == len(CASES)


def test_cli_exit_codes(tmp_path, capsys):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(json.dumps(_case()) + "\n", encoding="utf-8")
    assert runner.main(["--golden", str(golden), "--out", str(tmp_path / "r.json")]) == 1

    golden.write_text(json.dumps(_case(model=[])) + "\n", encoding="utf-8")
    assert runner.main(["--golden", str(golden), "--out", str(tmp_path / "r.json")]) == 2

    assert runner.main(["--case", "no-such-case", "--out", str(tmp_path / "r.json")]) == 2
    assert "no case with id no-such-case" in capsys.readouterr().err


def test_cli_runs_one_case(tmp_path, capsys):
    assert runner.main(["--case", "ask-total-30d", "--json", "--out", str(tmp_path / "r.json")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [c["id"] for c in report["cases"]] == ["ask-total-30d"]
