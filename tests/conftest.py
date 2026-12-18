"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _isolated_writable_files(tmp_path, monkeypatch):
    """No test may write the real data/actions.db, data/outbox.jsonl or data/traces.jsonl.

    Tests that need a specific store still pass their own path or set the env
    var themselves; this only changes the default.
    """
    monkeypatch.setenv("ACTIONS_DB", str(tmp_path / "default-actions.db"))
    monkeypatch.setenv("OUTBOX_PATH", str(tmp_path / "default-outbox.jsonl"))
    monkeypatch.setenv("TRACES_PATH", str(tmp_path / "default-traces.jsonl"))
