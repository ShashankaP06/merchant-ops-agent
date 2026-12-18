"""The CI eval gate: thresholds, baseline diff, --check exit codes. Offline."""
import copy
import json
import logging

import pytest

from merchant_ops import agent_tools, triage
from merchant_ops.evals import gate, runner

T = {"hard_rules": ["no_invented_ids", "privacy"], "max_errors": 0,
     "min_rates": {"recovery_accuracy": 0.9, "tool_use": 0.8},
     "modes": {"scripted": {"min_rates": {"recovery_accuracy": 1.0}}}}


@pytest.fixture(autouse=True)
def _quiet_agent_logs():
    logging.getLogger("merchant_ops").setLevel(logging.CRITICAL)
    yield
    logging.getLogger("merchant_ops").setLevel(logging.NOTSET)


def _report(cases, mode="replay"):
    """A report shaped like runner.run_all's, from [(id, result, {scorer: passed})]."""
    out = []
    for cid, result, scores in cases:
        out.append({"id": cid, "kind": "triage", "result": result,
                    "scores": [{"name": n, "passed": p, "detail": "" if p else "x"}
                               for n, p in scores.items()],
                    "metrics": {"latency_ms": 1.0, "model_calls": 2, "tool_calls": 1,
                                "input_tokens": 10, "output_tokens": 5},
                    **({"error": "StaleCassette: model call 1 differs"} if result == "error" else {})})
    by = {}
    for c in out:
        for s in c["scores"]:
            row = by.setdefault(s["name"], {"passed": 0, "total": 0})
            row["total"] += 1
            row["passed"] += s["passed"]
    return {"mode": mode, "now": "2026-12-01T12:00:00",
            "summary": {"cases": len(out), "passed": sum(c["result"] == "pass" for c in out),
                        "failed": sum(c["result"] == "fail" for c in out),
                        "errors": sum(c["result"] == "error" for c in out), "skipped": [],
                        "metrics": {}, "by_scorer": by},
            "cases": out}


GOOD = {"no_invented_ids": True, "privacy": True, "recovery_accuracy": True, "tool_use": True}


def _good(n=10, mode="replay"):
    return _report([(f"c{i}", "pass", dict(GOOD)) for i in range(n)], mode)


# ---- thresholds file ----

def test_committed_thresholds_are_valid_and_hard_rules_cover_ids_and_privacy():
    t = gate.load_thresholds()
    assert {"no_invented_ids", "privacy"} <= set(t["hard_rules"])
    assert t["max_errors"] == 0


@pytest.mark.parametrize("bad, message", [
    ({"hard_rules": ["nope"]}, "unknown scorer"),
    ({"min_rates": {"privacy": 0.9}, "hard_rules": ["privacy"]}, "hard rules already"),
    ({"min_rates": {"tool_use": 1.5}}, "between 0 and 1"),
    ({"modes": {"live": {"min_rates": {"tool_use": -0.1}}}}, "between 0 and 1"),
    ({"max_errors": -1}, "max_errors"),
])
def test_broken_thresholds_fail_loudly(tmp_path, bad, message):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(gate.ThresholdsError, match=message):
        gate.load_thresholds(path)


def test_mode_overrides_rates():
    assert gate.rates_for(T, "scripted") == {"recovery_accuracy": 1.0, "tool_use": 0.8}
    assert gate.rates_for(T, "replay") == {"recovery_accuracy": 0.9, "tool_use": 0.8}


# ---- check() ----

def test_a_clean_report_passes():
    assert gate.check(_good(), T) == []


def test_one_hard_rule_failure_breaks_the_gate_even_at_a_high_rate():
    r = _good(20)
    r = _report([(c["id"], "pass", dict(GOOD)) for c in r["cases"][:19]]
                + [("leaky", "fail", {**GOOD, "privacy": False})])
    problems = gate.check(r, T)
    assert len(problems) == 1
    assert "hard rule privacy" in problems[0] and "leaky" in problems[0]


def test_a_rate_may_wobble_down_to_its_minimum_but_not_below():
    ten = [(f"c{i}", "pass", dict(GOOD)) for i in range(9)]
    one_off = _report(ten + [("w", "fail", {**GOOD, "recovery_accuracy": False})])
    assert gate.check(one_off, T) == []  # 9/10 = 90% meets 0.9
    two_off = _report(ten[:8] + [(f"w{i}", "fail", {**GOOD, "recovery_accuracy": False})
                                 for i in range(2)])
    problems = gate.check(two_off, T)
    assert len(problems) == 1 and "recovery_accuracy passed 8/10 (80%)" in problems[0]
    assert "w0, w1" in problems[0]


def test_scripted_mode_is_held_to_its_own_stricter_rate():
    r = _report([(f"c{i}", "pass", dict(GOOD)) for i in range(9)]
                + [("w", "fail", {**GOOD, "recovery_accuracy": False})], mode="scripted")
    assert gate.check(r, T)  # 90% < 100% in scripted mode


def test_a_crashed_case_or_stale_cassette_breaks_the_gate_in_plain_words():
    r = _report([("c0", "pass", dict(GOOD)), ("old", "error", {})])
    problems = gate.check(r, T)
    assert len(problems) == 1
    assert "stale cassette" in problems[0] and "--record --case old" in problems[0]
    assert gate.check(r, {**T, "max_errors": 1}) == []


def test_a_rule_no_case_checked_is_not_a_pass():
    r = _report([("c0", "pass", {"no_invented_ids": True, "privacy": True})])
    problems = gate.check(r, T)
    assert any("recovery_accuracy: no case checked it" in p for p in problems)


# ---- baseline diff ----

def test_diff_lists_worse_better_new_and_removed_cases():
    base = _report([("a", "pass", dict(GOOD)), ("b", "fail", {**GOOD, "tool_use": False}),
                    ("gone", "pass", dict(GOOD))])
    now = _report([("a", "fail", {**GOOD, "recovery_accuracy": False}), ("b", "pass", dict(GOOD)),
                   ("fresh", "pass", dict(GOOD))])
    d = gate.diff(now, base)
    assert [e["id"] for e in d["worse"]] == ["a"]
    assert "now fails recovery_accuracy" in d["worse"][0]["detail"]
    assert [e["id"] for e in d["better"]] == ["b"]
    assert d["new"] == ["fresh"] and d["removed"] == ["gone"]


def test_diff_ignores_latency_but_not_model_calls():
    base = _good(2)
    slower = copy.deepcopy(base)
    slower["cases"][0]["metrics"]["latency_ms"] = 9999.0
    assert not gate.has_changes(gate.diff(slower, base))
    chattier = copy.deepcopy(base)
    chattier["cases"][0]["metrics"]["model_calls"] = 5
    d = gate.diff(chattier, base)
    assert [e["id"] for e in d["changed"]] == ["c0"] and "model_calls 2 -> 5" in d["changed"][0]["detail"]


def test_committed_scripted_baseline_matches_the_golden_set():
    baseline = gate.load_baseline(gate.baseline_path("scripted"))
    assert baseline is not None and baseline["mode"] == "scripted"
    assert {c["id"] for c in baseline["cases"]} == {c["id"] for c in runner.load_cases()}
    assert "latency_ms" not in baseline["cases"][0]["metrics"]


def test_markdown_scorecard_says_why():
    r = _report([("leaky", "fail", {**GOOD, "privacy": False})])
    md = gate.render_markdown(r, T, gate.check(r, T), None, "evals/baselines/replay.json")
    assert md.startswith("## ❌ Evals regressed")
    assert "hard rule privacy broken in leaky" in md and "| `privacy` | hard | 0/1 |" in md


# ---- the CLI ----

def _args(tmp_path, *extra):
    return ["--out", str(tmp_path / "r.json"), "--baseline", str(tmp_path / "base.json"), *extra]


def test_check_passes_on_main_and_writes_the_summary(tmp_path, capsys):
    summary = tmp_path / "summary.md"
    assert runner.main(_args(tmp_path, "--check", "--summary", str(summary))) == 0
    assert "Eval gate passed." in capsys.readouterr().out
    assert summary.read_text().startswith("## ✅ Eval gate passed")


def test_check_fails_when_the_playbook_breaks(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(triage.PLAYBOOK, "BANK_TIMEOUT", "flag_for_human")
    assert runner.main(_args(tmp_path, "--check")) == 1
    assert "Evals regressed" in capsys.readouterr().out


def test_check_fails_when_the_privacy_filter_breaks(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(agent_tools, "model_view", lambda name, result: result)
    assert runner.main(_args(tmp_path, "--check")) == 1
    assert "hard rule privacy broken" in capsys.readouterr().out


def test_update_baseline_saves_a_stable_report_only_when_the_gate_passes(tmp_path, capsys,
                                                                         monkeypatch):
    base = tmp_path / "base.json"
    assert runner.main(_args(tmp_path, "--update-baseline")) == 0
    saved = json.loads(base.read_text())
    assert saved == runner.stable(json.loads((tmp_path / "r.json").read_text()))
    assert runner.main(_args(tmp_path, "--check")) == 0
    assert "Same as the baseline" in capsys.readouterr().out

    monkeypatch.setitem(triage.PLAYBOOK, "BANK_TIMEOUT", "flag_for_human")
    assert runner.main(_args(tmp_path, "--update-baseline")) == 1
    assert json.loads(base.read_text()) == saved
    out = capsys.readouterr()
    assert "Worse: triage-7d-all (pass -> fail)" in out.out
    assert "Baseline not updated" in out.err


def test_check_config_errors_exit_2(tmp_path, capsys):
    bad = tmp_path / "t.json"
    bad.write_text('{"hard_rules": ["nope"]}')
    assert runner.main(_args(tmp_path, "--check", "--thresholds", str(bad))) == 2
    assert runner.main(_args(tmp_path, "--update-baseline", "--case", "ask-total-30d")) == 2
