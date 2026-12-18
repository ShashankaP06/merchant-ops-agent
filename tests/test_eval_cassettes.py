"""Record/replay cassettes: deterministic replay, stale detection, nothing secret saved.

The "real" model here is the scripted one wrapped in RecordingClient, so the
whole round trip runs offline; the recording code doesn't know the difference.
"""
import json
import logging

import pytest

from merchant_ops import agent
from merchant_ops.evals import cassettes, runner
from merchant_ops.evals.cassettes import (MissingCassette, RecordingClient, ReplayClient,
                                          StaleCassette, UnsafeCassette)
from merchant_ops.evals.scripted import ScriptedModel

CASES = runner.load_cases()
REAL = [c for c in CASES if runner.runs_in(c, "replay")]


@pytest.fixture(autouse=True)
def _quiet_agent_logs():
    logging.getLogger("merchant_ops").setLevel(logging.CRITICAL)
    yield
    logging.getLogger("merchant_ops").setLevel(logging.NOTSET)


def record(cases, directory):
    """Record `cases` with the scripted model standing in for a real provider."""
    def client_for(case):
        return RecordingClient(ScriptedModel(case["model"]), case["id"])

    def after(case, client, result):
        assert result["result"] != "error", result
        cassettes.save(client.cassette(), directory)

    return runner.run_all(cases, client_for=client_for, mode="record", after=after)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cassettes")
    logging.getLogger("merchant_ops").setLevel(logging.CRITICAL)
    report = record(REAL, directory)
    return directory, report


def _scores(report):
    return [(c["id"], c["result"], c["scores"], c["answer"]) for c in report["cases"]]


# ---- modes ----

def test_scripted_only_cases_are_the_deliberate_mistakes_and_outages():
    scripted_only = {c["id"] for c in CASES if not runner.runs_in(c, "replay")}
    assert "triage-model-invents-id" in scripted_only
    assert "triage-provider-down-before-fetch" in scripted_only
    assert "triage-30d-default" not in scripted_only
    assert len(REAL) >= 8  # enough real-model cases to be worth recording


def test_replay_skips_scripted_only_cases_and_says_so(recorded):
    directory, _ = recorded
    report = runner.run_all(CASES, client_for=runner.replay_client(directory), mode="replay")
    assert report["summary"]["cases"] == len(REAL)
    assert set(report["summary"]["skipped"]) == {c["id"] for c in CASES} - {c["id"] for c in REAL}
    assert "Skipped" in runner.render(report)


# ---- round trip ----

def test_replay_reproduces_the_recorded_run_exactly(recorded):
    directory, recorded_report = recorded
    replayed = runner.run_all(REAL, client_for=runner.replay_client(directory), mode="replay")
    assert replayed["summary"]["errors"] == 0
    assert _scores(replayed) == _scores(recorded_report)


def test_replay_is_deterministic(recorded):
    directory, _ = recorded
    run = lambda: runner.run_all(REAL, client_for=runner.replay_client(directory), mode="replay")
    assert runner.stable(run()) == runner.stable(run())


def test_cassette_records_metadata_and_is_readable_json(recorded):
    directory, _ = recorded
    data = json.loads(cassettes.path_for("ask-total-30d", directory).read_text(encoding="utf-8"))
    assert data["format"] == cassettes.FORMAT and data["case_id"] == "ask-total-30d"
    assert data["providers"] == ["scripted"]
    assert data["recorded_at"]
    assert len(data["interactions"]) == 2
    first = data["interactions"][0]
    assert first["request_hash"] == cassettes.request_hash(first["messages"],
                                                           agent.AGENT_TOOL_SCHEMAS)
    assert "_provider" not in first["response"]


def test_replay_marks_the_provider_like_the_real_client(recorded):
    directory, _ = recorded
    client = ReplayClient.load("ask-total-30d", directory)
    out = agent.run_agent(REAL_BY_ID["ask-total-30d"]["input"]["question"], client,
                          now=runner.FIXED_NOW, db_path=_db(directory))
    assert out["provider"] == "scripted" and out["stop_reason"] == "answered"


REAL_BY_ID = {c["id"]: c for c in REAL}


def _db(tmp):
    from merchant_ops.seed_db import seed
    path = tmp / "merchant.db"
    return path if path.exists() else seed(path, now=runner.FIXED_NOW)


# ---- stale recordings are refused, never replayed ----

def test_a_changed_question_is_stale(recorded):
    directory, _ = recorded
    case = {**REAL_BY_ID["ask-total-30d"],
            "input": {"question": "How much did we lose last month?"}}
    result = runner.run_all([case], client_for=runner.replay_client(directory),
                            mode="replay")["cases"][0]
    assert result["result"] == "error"
    assert "StaleCassette" in result["error"] and "the question" in result["error"]


def test_a_changed_tool_schema_is_stale(recorded, monkeypatch):
    directory, _ = recorded
    schemas = json.loads(json.dumps(agent.AGENT_TOOL_SCHEMAS))
    schemas[0]["function"]["description"] += " (edited)"
    monkeypatch.setattr(agent, "AGENT_TOOL_SCHEMAS", schemas)
    result = runner.run_all([REAL_BY_ID["ask-total-30d"]],
                            client_for=runner.replay_client(directory), mode="replay")["cases"][0]
    assert result["result"] == "error" and "tool definitions changed" in result["error"]


def test_a_changed_system_prompt_is_stale(recorded):
    directory, _ = recorded
    client = ReplayClient.load("ask-total-30d", directory)
    question = REAL_BY_ID["ask-total-30d"]["input"]["question"]
    with pytest.raises(StaleCassette, match="the system prompt"):
        agent.run_agent(question, client, system_prompt=agent.SYSTEM_PROMPT + "\nBe brief.",
                        now=runner.FIXED_NOW, db_path=_db(directory))


def test_more_model_calls_than_recorded_is_stale():
    client = ReplayClient({"case_id": "x", "interactions": []})
    with pytest.raises(StaleCassette, match="only 0 were recorded"):
        client.chat([{"role": "user", "content": "hi"}])


def test_a_missing_cassette_is_an_error_for_that_case_only(tmp_path, recorded):
    directory, _ = recorded
    report = runner.run_all(REAL[:2], client_for=runner.replay_client(tmp_path), mode="replay")
    assert {c["result"] for c in report["cases"]} == {"error"}
    assert "MissingCassette" in report["cases"][0]["error"]
    with pytest.raises(MissingCassette, match="--record"):
        cassettes.load("nope", tmp_path)


def test_an_old_format_is_refused(tmp_path):
    (tmp_path / "x.json").write_text('{"format": 0, "case_id": "x"}', encoding="utf-8")
    with pytest.raises(StaleCassette, match="format"):
        cassettes.load("x", tmp_path)


# ---- nothing secret or personal in a cassette ----

def _cassette(text):
    return {"format": cassettes.FORMAT, "case_id": "x", "interactions": [
        {"messages": [{"role": "user", "content": "hi"}],
         "response": {"choices": [{"message": {"content": text}}]}}]}


@pytest.mark.parametrize("text, problem", [
    ("key gsk_abcdefghijklmnopqrstuvwxyz123456", "API key"),
    ("AIzaSyA1234567890abcdefghijklmnopqrstu", "API key"),
    ("Authorization: Bearer abc.def.ghijklmnop", "bearer token"),
    ("write to asha1@example.com", "email"),
    ("call +91 9339670711", "phone"),
])
def test_unsafe_cassettes_are_refused_on_save_and_load(tmp_path, text, problem):
    with pytest.raises(UnsafeCassette, match=problem):
        cassettes.save(_cassette(text), tmp_path)
    assert not (tmp_path / "x.json").exists()  # refused before writing
    (tmp_path / "x.json").write_text(json.dumps(_cassette(text)), encoding="utf-8")
    with pytest.raises(UnsafeCassette):
        cassettes.load("x", tmp_path)


def test_the_configured_key_itself_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "my-very-secret-key")
    with pytest.raises(UnsafeCassette, match=r"\$GROQ_API_KEY"):
        cassettes.save(_cassette("echo my-very-secret-key"), tmp_path)


def test_recorded_golden_cassettes_are_clean(recorded):
    directory, _ = recorded
    for path in directory.glob("*.json"):
        cassettes.check_clean(json.loads(path.read_text(encoding="utf-8")))


# ---- CLI ----

def test_cli_record_then_replay(tmp_path, monkeypatch, capsys):
    """--record with a stand-in provider, then --replay from what it saved."""
    scripts = iter(c["model"] for c in REAL)
    monkeypatch.setattr(runner, "real_client", lambda provider=None: ScriptedModel(next(scripts)))
    monkeypatch.setattr(runner, "configured_providers", lambda provider=None: ["scripted"])
    out, tapes = str(tmp_path / "r.json"), str(tmp_path / "tapes")

    assert runner.main(["--record", "--provider", "groq", "--cassettes", tapes, "--out", out]) == 0
    text = capsys.readouterr().out
    assert f"Saved {len(REAL)} cassette(s)" in text and "Skipped" in text

    assert runner.main(["--replay", "--cassettes", tapes, "--out", out]) == 0
    assert f"{len(REAL)} passed, 0 failed, 0 errors" in capsys.readouterr().out


def test_cli_record_keeps_the_old_cassette_when_a_provider_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "real_client",
                        lambda provider=None: ScriptedModel([{"fail": "llm_unavailable"}]))
    monkeypatch.setattr(runner, "configured_providers", lambda provider=None: ["scripted"])
    tapes = tmp_path / "tapes"
    code = runner.main(["--record", "--case", "ask-total-30d", "--cassettes", str(tapes),
                        "--out", str(tmp_path / "r.json")])
    # The agent turns the outage into a calm answer, but that must not be saved as
    # what the model says: the case is an error and nothing is written.
    assert code == 2
    assert not tapes.exists() or not list(tapes.glob("*.json"))
    assert "provider failed" in capsys.readouterr().out


def test_cli_replay_without_cassettes_is_an_error(tmp_path, capsys):
    code = runner.main(["--replay", "--cassettes", str(tmp_path), "--out", str(tmp_path / "r.json")])
    assert code == 2
    assert "MissingCassette" in capsys.readouterr().out


def test_real_client_can_be_limited_to_one_provider():
    assert [p.name for p in runner.real_client("gemini").providers] == ["gemini"]
    with pytest.raises(ValueError):
        runner.real_client("openai")


def test_cli_record_without_keys_stops_early(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)  # ignore a local .env
    assert runner.main(["--record", "--provider", "groq", "--cassettes", str(tmp_path), "--out", str(tmp_path / "r")]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))
