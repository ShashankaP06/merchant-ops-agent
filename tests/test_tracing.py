"""Tracing: one trace per run, nested timed spans, nothing personal in it, never breaks a run."""
import json
import logging
import os
import sqlite3
from datetime import datetime

import pytest

from merchant_ops import actions, tracing, traces
from merchant_ops.agent import run_agent
from merchant_ops.evals import runner
from merchant_ops.providers import AllProvidersFailed, LLMClient, Provider
from merchant_ops.seed_db import seed
from merchant_ops.triage import triage_failed_payments
from fakes import FakeLLM, answer, calls, tool_call

NOW = datetime(2026, 12, 1, 12, 0, 0)
EMAIL, PHONE, KEY = "asha.rao@example.com", "+91 98765 43210", "gsk_" + "A1b2C3d4" * 4


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("data") / "merchant.db", now=NOW)


def usage(response, prompt, completion):
    return {**response, "model": "test-model",
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def two_step_llm():
    return FakeLLM(
        usage(calls(tool_call("t1", "summarize_failures", {"since_days": 30})), 100, 10),
        usage(answer("You lost ₹2,097."), 250, 30))


def by_name(rec, name):
    return [s for s in rec["spans"] if s["name"] == name]


def triage_llm(items=None):
    items = items if items is not None else [
        {"order_id": "ORD-1120", "recovery": "send_reminder_later", "rationale": "Low balance."}]
    return FakeLLM(calls(tool_call("f1", "get_failed_payments", {"since_days": 30, "limit": 1})),
                   answer(json.dumps({"summary": "1 failed order.", "items": items})))


# ---- the span tree ----

def test_an_agent_run_is_one_trace_of_nested_timed_spans(db):
    tracer = tracing.MemoryTracer()
    out = run_agent("How much did we lose?", two_step_llm(), db_path=db, now=NOW, tracer=tracer)

    assert len(tracer.records) == 1
    rec = tracer.records[0]
    assert rec["run_id"] == out["run_id"] and rec["name"] == "agent" and rec["status"] == "ok"
    assert [s["name"] for s in rec["spans"]] == ["agent", "chat", "tool", "chat"]
    root = rec["spans"][0]
    assert root["parent_id"] is None
    assert all(s["parent_id"] == root["span_id"] for s in rec["spans"][1:])
    assert all(s["duration_ms"] >= 0 and s["status"] == "ok" for s in rec["spans"])
    assert root["attributes"]["stop_reason"] == "answered"
    assert root["attributes"][tracing.PROVIDER] == "fake"

    tool = by_name(rec, "tool")[0]["attributes"]
    assert tool[tracing.TOOL_NAME] == "summarize_failures" and tool["outcome"] == "ok"
    assert tool["step"] == 1 and tool[tracing.TOOL_CALL_ID] == "t1"


def test_model_spans_record_provider_model_and_tokens(db):
    tracer = tracing.MemoryTracer()
    run_agent("loss?", two_step_llm(), db_path=db, now=NOW, tracer=tracer)
    rec = tracer.records[0]

    first = by_name(rec, "chat")[0]["attributes"]
    assert first[tracing.PROVIDER] == "fake" and first[tracing.RESPONSE_MODEL] == "test-model"
    assert (first[tracing.INPUT_TOKENS], first[tracing.OUTPUT_TOKENS]) == (100, 10)
    assert first["tool_calls"] == 1 and first["step"] == 1
    assert rec["totals"] == {"model_calls": 2, "tool_calls": 1,
                             "input_tokens": 350, "output_tokens": 40}


def test_triage_is_the_root_with_the_agent_inside(db):
    tracer = tracing.MemoryTracer()
    out = triage_failed_payments(triage_llm(), limit=1, db_path=db, now=NOW, tracer=tracer)

    assert len(tracer.records) == 1  # one trace, not one for triage and one for the agent
    rec = tracer.records[0]
    assert out["run"]["run_id"] == rec["run_id"]
    names = {s["span_id"]: s["name"] for s in rec["spans"]}
    assert [(s["name"], names.get(s["parent_id"])) for s in rec["spans"]] == [
        ("triage", None), ("agent", "triage"), ("chat", "agent"), ("tool", "agent"),
        ("chat", "agent")]
    assert rec["spans"][0]["attributes"]["status"] == "ok"


def test_retries_and_fallback_show_as_http_spans_under_the_model_call(db):
    replies = [(429, {}), (0, {"error": "refused"}), (503, {}),
               (200, usage(answer("hi"), 5, 1))]
    client = LLMClient(providers=[Provider("groq", "http://g", "m1", "key"),
                                  Provider("nokey", "http://n", "m2", None),
                                  Provider("gemini", "http://x", "m3", "key")],
                       transport=lambda *a: replies.pop(0), sleep=lambda s: None, max_retries=1)
    tracer = tracing.MemoryTracer()
    run_agent("hi", client, db_path=db, now=NOW, tracer=tracer)
    rec = tracer.records[0]

    chat = by_name(rec, "chat")[0]
    http = by_name(rec, "http")
    assert all(h["parent_id"] == chat["span_id"] for h in http)
    assert [(h["attributes"][tracing.PROVIDER], h["attributes"]["attempt"],
             h["attributes"][tracing.HTTP_STATUS], h["status"]) for h in http] == [
        ("groq", 1, 429, "error"), ("groq", 2, 0, "error"),
        ("gemini", 1, 503, "error"), ("gemini", 2, 200, "ok")]
    assert http[1]["attributes"][tracing.ERROR_TYPE] == "connection_failed"
    assert chat["attributes"]["skipped_providers"] == ["nokey"]
    assert chat["attributes"][tracing.PROVIDER] == "gemini"


def test_all_providers_failing_marks_the_run_as_an_error(db):
    tracer = tracing.MemoryTracer()
    out = run_agent("loss?", FakeLLM(AllProvidersFailed("groq: HTTP 429")), db_path=db,
                    now=NOW, tracer=tracer)
    rec = tracer.records[0]
    assert out["stop_reason"] == "llm_unavailable" and rec["status"] == "error"
    chat = by_name(rec, "chat")[0]
    assert chat["status"] == "error"
    assert chat["attributes"][tracing.ERROR_TYPE] == "AllProvidersFailed"


def test_a_tool_system_error_is_an_error_span(db, tmp_path):
    tracer = tracing.MemoryTracer()
    llm = FakeLLM(calls(tool_call("t1", "summarize_failures", {"since_days": 30})),
                  answer("The data is unavailable."))
    run_agent("loss?", llm, db_path=tmp_path / "missing.db", now=NOW, tracer=tracer)
    tool = by_name(tracer.records[0], "tool")[0]
    assert tool["status"] == "error" and tool["attributes"]["outcome"] == "system_error"


def test_an_exception_in_traced_code_is_recorded_and_re_raised():
    tracer = tracing.MemoryTracer()
    with pytest.raises(ValueError, match="boom"):
        with tracer.run("job"):
            with tracing.span("step"):
                raise ValueError("boom")
    rec = tracer.records[0]
    assert [s["status"] for s in rec["spans"]] == ["error", "error"]
    assert rec["spans"][1]["attributes"][tracing.ERROR_TYPE] == "ValueError"


def test_outside_a_run_spans_do_nothing():
    assert tracing.current_run_id() is None
    with tracing.span("loose", x=1) as s:
        s.set(y=2)
        s.fail("nothing")
    assert s is tracing.NO_SPAN and tracing.current_run_id() is None


def test_the_default_tracer_writes_nothing(db):
    out = run_agent("loss?", two_step_llm(), db_path=db, now=NOW)
    assert len(out["run_id"]) == 32
    assert not os.path.exists(os.environ["TRACES_PATH"])


# ---- privacy ----

def test_no_email_phone_or_key_reaches_the_trace_file(db, tmp_path):
    path = tmp_path / "traces.jsonl"
    question = f"Did {EMAIL} ({PHONE}) pay? My key is {KEY}"
    llm = FakeLLM(calls(tool_call("t1", "get_order", {"order_id": f"ORD-1120 {EMAIL} {PHONE}"})),
                  answer("Checked."))
    run_agent(question, llm, db_path=db, now=NOW, tracer=tracing.Tracer(path))

    text = path.read_text(encoding="utf-8")
    for leak in (EMAIL, "98765", KEY, "example.com"):
        assert leak not in text
    assert "[email]" in text and "[phone]" in text and "[secret]" in text


def test_clean_masks_nested_values_and_caps_size():
    out = tracing.clean({"a": [EMAIL, {"b": PHONE}], "n": 3, "long": "x" * 1000})
    assert out["a"] == ["[email]", {"b": "[phone]"}] and out["n"] == 3
    assert len(out["long"]) == tracing.MAX_STR + 1


# ---- tracing never breaks a run ----

def test_a_trace_that_cannot_be_written_does_not_break_the_run(db, tmp_path, caplog):
    unwritable = tmp_path / "a-directory"
    unwritable.mkdir()
    with caplog.at_level(logging.WARNING, logger="merchant_ops.tracing"):
        out = triage_failed_payments(triage_llm(), limit=1, db_path=db, now=NOW,
                                     tracer=tracing.Tracer(unwritable))
    assert out["status"] == "ok" and out["items"][0]["order_id"] == "ORD-1120"
    assert "could not write trace" in caplog.text


def test_an_exporter_that_raises_does_not_break_the_run(db, caplog):
    class Broken(tracing.Tracer):
        def export(self, rec):
            raise OSError("disk full")
    out = run_agent("loss?", two_step_llm(), db_path=db, now=NOW, tracer=Broken())
    assert out["stop_reason"] == "answered"
    assert "could not write trace" in caplog.text


def test_an_attribute_that_cannot_be_recorded_does_not_break_the_run(caplog):
    class Weird:
        def __str__(self):
            raise RuntimeError("no str for you")
    tracer = tracing.MemoryTracer()
    with tracer.run("job", weird=Weird(), ok=1):
        pass
    assert tracer.records[0]["spans"][0]["attributes"] == {"ok": 1}
    assert "could not record attribute" in caplog.text


def test_runs_are_appended_one_line_each(db, tmp_path):
    path = tmp_path / "traces.jsonl"
    ids = [run_agent("loss?", two_step_llm(), db_path=db, now=NOW,
                     tracer=tracing.Tracer(path))["run_id"] for _ in range(2)]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["run_id"] for line in lines] == ids


# ---- run IDs on proposals ----

def test_proposals_remember_the_run_that_suggested_them(db, tmp_path):
    store = tmp_path / "actions.db"
    tri = triage_failed_payments(triage_llm(), limit=1, db_path=db, now=NOW)
    created = actions.propose_from_triage(tri, store=store, now=NOW)["created"]
    assert created[0]["run_id"] == tri["run"]["run_id"]
    assert actions.list_proposals(store=store)[0]["run_id"] == tri["run"]["run_id"]


def test_propose_recovery_inside_a_run_records_its_id(db, tmp_path):
    store = tmp_path / "actions.db"
    tracer = tracing.MemoryTracer()
    with tracer.run("job"):
        actions.propose_recovery("ORD-1120", db_path=db, store=store, now=NOW)
    actions.propose_recovery("ORD-1010", db_path=db, store=store, now=NOW)  # e.g. MCP: no run
    rows = {p["order_id"]: p["run_id"] for p in actions.list_proposals(store=store)}
    assert rows == {"ORD-1120": tracer.records[0]["run_id"], "ORD-1010": None}


def test_a_store_without_run_id_is_migrated(tmp_path):
    old = tmp_path / "old.db"
    schema = actions.SCHEMA.replace(",\n    run_id         TEXT", "")
    with sqlite3.connect(old) as con:
        con.executescript(schema)
        assert "run_id" not in {r[1] for r in con.execute("PRAGMA table_info(proposals)")}
        con.execute("INSERT INTO proposals (order_id, failure_reason, failed_at, recovery, "
                    "audience, message, triage_status, created_at) VALUES "
                    "('ORD-1', 'BANK_TIMEOUT', 't', 'retry_payment', 'customer', 'm', 'ok', 'c')")
    con.close()
    actions.connect_store(old).close()
    actions.connect_store(old).close()  # idempotent
    [row] = actions.list_proposals(store=old)
    assert row["order_id"] == "ORD-1" and row["run_id"] is None


# ---- the traces CLI ----

@pytest.fixture
def trace_file(db, tmp_path):
    path = tmp_path / "traces.jsonl"
    tracer = tracing.Tracer(path)
    ids = [triage_failed_payments(triage_llm(), limit=1, db_path=db, now=NOW,
                                  tracer=tracer)["run"]["run_id"],
           run_agent("loss?", two_step_llm(), db_path=db, now=NOW, tracer=tracer)["run_id"]]
    return path, ids


def test_cli_list_shows_recent_runs_newest_first(trace_file, capsys):
    path, ids = trace_file
    assert traces.main(["--file", str(path), "list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("STARTED")
    assert ids[1] in out[1] and "agent" in out[1] and "350/40" in out[1]
    assert ids[0] in out[2] and "triage" in out[2]


def test_cli_show_prints_the_span_tree(trace_file, capsys):
    path, ids = trace_file
    assert traces.main(["--file", str(path), "show", ids[1][:8]]) == 0
    out = capsys.readouterr().out
    assert f"run {ids[1]}" in out and "2 model call(s), 1 tool call(s)" in out
    assert "├─ chat" in out and "├─ tool" in out and "└─ chat" in out
    assert "in_tokens=100" in out and "tool=summarize_failures" in out


def test_cli_show_json_and_unknown_ids(trace_file, capsys):
    path, ids = trace_file
    assert traces.main(["--file", str(path), "show", ids[0], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == ids[0]
    assert traces.main(["--file", str(path), "show", "nope"]) == 1
    assert traces.main(["--file", str(path), "show", ""]) == 1  # ambiguous: matches both


def test_cli_skips_damaged_lines_and_handles_no_file(trace_file, tmp_path, capsys):
    path, ids = trace_file
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"half a line\n')
    assert traces.main(["--file", str(path), "list"]) == 0
    captured = capsys.readouterr()
    assert "skipped 1 damaged line" in captured.err and ids[0] in captured.out
    assert traces.main(["--file", str(tmp_path / "none.jsonl"), "list"]) == 0
    assert "No traces yet" in capsys.readouterr().out


# ---- evals report cost per case ----

def test_eval_cases_report_latency_calls_and_tokens():
    case = next(c for c in runner.load_cases() if c["kind"] == "triage")
    report = runner.run_all([case])
    m = report["cases"][0]["metrics"]
    assert set(m) == set(runner.METRICS)
    assert m["model_calls"] >= 1 and m["tool_calls"] >= 1 and m["latency_ms"] >= 0
    assert report["summary"]["metrics"]["model_calls"] == m["model_calls"]
    assert "latency_ms" not in runner.stable(report)["cases"][0]["metrics"]
