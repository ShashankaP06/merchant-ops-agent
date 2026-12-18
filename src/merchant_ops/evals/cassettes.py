"""Record real model answers once, replay them offline forever (a "cassette").

    RecordingClient(LLMClient(), case_id)   passes every chat() through and keeps it
    ReplayClient.load(case_id)               answers from the saved file, no network

Why: CI has no API keys and must be deterministic, but the scripted model in
`scripted.py` only ever behaves well. A cassette is what a real model really
said, so replayed evals measure the model, for free, on every push.

A replay must never return the wrong answer silently. Each saved request is
keyed by a hash of exactly what the model was sent (messages + tool
definitions). If the agent now sends something else (a prompt was edited, a
tool schema changed, a tool returns different data), the hashes differ and
replay raises `StaleCassette` saying what changed. The fix is to re-record.

Nothing secret or personal may be saved: API keys never reach `chat()`, and
`check_clean` refuses (on save *and* on load) a cassette containing anything
that looks like a key, a bearer token, an email or a phone number.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from merchant_ops.agent import ChatClient
from merchant_ops.agent_tools import redact

REPO = Path(__file__).resolve().parents[3]
CASSETTES = REPO / "evals" / "cassettes"
FORMAT = 1


class CassetteError(RuntimeError):
    """Base class: a replay can't be trusted."""


class MissingCassette(CassetteError):
    """No recording exists for this case."""


class StaleCassette(CassetteError):
    """The agent's request no longer matches the recording."""


class UnsafeCassette(CassetteError):
    """The cassette contains something that looks secret or personal."""


# ---- hashing ----

def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:16]


def request_hash(messages: list[dict], tools: list[dict] | None) -> str:
    """What the model was sent, and nothing else (not the provider, not the time)."""
    return digest({"messages": messages, "tools": tools or []})


# ---- safety ----

_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),          # Groq
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),       # Google / Gemini
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),        # OpenAI-style
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}"),
]
_KEY_ENV_VARS = ("GROQ_API_KEY", "GEMINI_API_KEY")


def check_clean(cassette: dict) -> None:
    """Raise UnsafeCassette if the cassette holds a key, a token, an email or a phone."""
    text = _canonical(cassette)
    problems = []
    for var in _KEY_ENV_VARS:
        value = os.environ.get(var)
        if value and len(value) >= 8 and value in text:
            problems.append(f"the value of ${var}")
    if any(p.search(text) for p in _SECRET_PATTERNS):
        problems.append("something that looks like an API key or bearer token")
    if redact(text) != text:
        problems.append("an email address or phone number")
    if problems:
        raise UnsafeCassette(f"cassette {cassette.get('case_id')!r} contains "
                             + " and ".join(problems))


# ---- files ----

def path_for(case_id: str, directory: str | Path = CASSETTES) -> Path:
    return Path(directory) / f"{case_id}.json"


def load(case_id: str, directory: str | Path = CASSETTES) -> dict:
    path = path_for(case_id, directory)
    if not path.exists():
        raise MissingCassette(f"no recording for case {case_id!r} ({path.name}); "
                              "record it with `python -m merchant_ops.evals --record`")
    cassette = json.loads(path.read_text(encoding="utf-8"))
    if cassette.get("format") != FORMAT:
        raise StaleCassette(f"{path.name} has format {cassette.get('format')}, "
                            f"expected {FORMAT}; re-record it")
    check_clean(cassette)
    return cassette


def save(cassette: dict, directory: str | Path = CASSETTES) -> Path:
    check_clean(cassette)  # refuse before anything touches the disk
    path = path_for(cassette["case_id"], directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ---- clients ----

class RecordingClient:
    """Wraps a real client: every chat() goes through and is kept for `cassette()`."""

    def __init__(self, inner: ChatClient, case_id: str, *, now: datetime | None = None):
        self.inner = inner
        self.case_id = case_id
        self.recorded_at = (now or datetime.now(timezone.utc)).replace(microsecond=0)
        self.interactions: list[dict] = []
        self.failure: str | None = None  # set if any call failed: don't save a half-recording

    def chat(self, messages, tools=None):
        sent = copy.deepcopy(messages)
        try:
            response = self.inner.chat(messages, tools=tools)
        except Exception as exc:
            # The agent turns an outage into a calm answer, so the case may still
            # "finish". Remember it: an outage must not become the recorded truth.
            self.failure = f"{type(exc).__name__} on model call {len(self.interactions) + 1}"
            raise
        saved = {k: v for k, v in response.items() if k != "_provider"}
        self.interactions.append({
            "request_hash": request_hash(sent, tools),
            "tools_hash": digest(tools or []),
            "provider": response.get("_provider"),
            "model": response.get("model"),
            "messages": sent,
            "response": saved,
        })
        return response

    def cassette(self) -> dict:
        return {
            "format": FORMAT,
            "case_id": self.case_id,
            "recorded_at": self.recorded_at.isoformat(),
            "providers": sorted({i["provider"] for i in self.interactions if i["provider"]}),
            "models": sorted({i["model"] for i in self.interactions if i["model"]}),
            "interactions": self.interactions,
        }


def _what_changed(recorded: dict, messages: list[dict], tools) -> str:
    if digest(tools or []) != recorded.get("tools_hash"):
        return "the tool definitions changed"
    old = recorded.get("messages", [])
    for i, (a, b) in enumerate(zip(old, messages)):
        if a != b:
            role = b.get("role", "?")
            what = {"system": "the system prompt", "user": "the question",
                    "tool": "a tool result", "assistant": "the conversation"}.get(role, role)
            return f"message {i} ({what}) changed"
    if len(old) != len(messages):
        return f"the request has {len(messages)} messages, the recording {len(old)}"
    return "the request changed"


class ReplayClient:
    """Answers from a cassette, in order, and refuses any request it wasn't recorded with."""

    def __init__(self, cassette: dict):
        self.cassette = cassette
        self.case_id = cassette.get("case_id")
        self.interactions = cassette.get("interactions", [])
        self.calls = 0

    @classmethod
    def load(cls, case_id: str, directory: str | Path = CASSETTES) -> "ReplayClient":
        return cls(load(case_id, directory))

    def chat(self, messages, tools=None):
        step = self.calls + 1
        if self.calls >= len(self.interactions):
            raise StaleCassette(f"{self.case_id}: the agent made model call {step}, but only "
                                f"{len(self.interactions)} were recorded; re-record it")
        recorded = self.interactions[self.calls]
        if request_hash(messages, tools) != recorded["request_hash"]:
            raise StaleCassette(f"{self.case_id}: model call {step} differs from the recording "
                                f"({_what_changed(recorded, messages, tools)}); re-record it")
        self.calls += 1
        return {**copy.deepcopy(recorded["response"]), "_provider": recorded.get("provider")}
