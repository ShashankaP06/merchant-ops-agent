"""Seeder and tools must agree on where the DB lives (issue #12)."""

import os
import subprocess
import sys
from pathlib import Path

from merchant_ops import tools
from merchant_ops.seed_db import DEFAULT_DB, resolve_db_path, seed


def test_resolve_prefers_arg_then_env_then_default(tmp_path, monkeypatch):
    monkeypatch.delenv("MERCHANT_DB", raising=False)
    assert resolve_db_path() == DEFAULT_DB

    monkeypatch.setenv("MERCHANT_DB", str(tmp_path / "env.db"))
    assert resolve_db_path() == tmp_path / "env.db"           # str env var -> Path
    assert resolve_db_path(tmp_path / "arg.db") == tmp_path / "arg.db"  # arg wins
    assert resolve_db_path(str(tmp_path / "s.db")) == tmp_path / "s.db"


def test_seed_then_tools_use_same_file_from_env(tmp_path, monkeypatch):
    target = tmp_path / "demo.db"
    monkeypatch.setenv("MERCHANT_DB", str(target))

    assert seed() == target          # env var read at call time, not import time
    assert target.exists()
    assert tools.summarize_failures()["failed_orders"] > 0  # tools open the same file


def test_explicit_path_beats_env_for_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("MERCHANT_DB", str(tmp_path / "env.db"))
    out = seed(tmp_path / "arg.db")
    assert out == tmp_path / "arg.db" and out.exists()
    assert not (tmp_path / "env.db").exists()


def test_module_cli_honours_env_and_prints_path(tmp_path):
    target = tmp_path / "cli.db"
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "MERCHANT_DB": str(target),
           "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-m", "merchant_ops.seed_db"], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert str(target) in out
    assert target.exists()
