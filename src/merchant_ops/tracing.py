"""Tracing for agent runs: a run ID and a tree of timed spans, written as JSON lines.

A **trace** is one run (a triage, or one question to the agent). It is made of
**spans**: one for the run itself and one child for each step inside it. With
the triage CLI the tree looks like this:

    triage                        the whole run
    └─ agent                      run_agent: the tool-calling loop
       ├─ chat                    one model call (step 1)
       │  ├─ http                 one HTTP attempt: groq, 429
       │  └─ http                 the retry: groq, 200
       ├─ tool                    get_failed_payments
       └─ chat                    step 2: the final answer

Each span records its start time, duration, status (ok or error) and a few
attributes: provider, model, tokens, tool name, HTTP status, stop reason.

How it fits together:

- `Tracer.run(name)` starts a trace (or, inside one already, just a child
  span). `span(name)` opens a child of whatever span is current. The current
  span lives in a `ContextVar`, so nested code finds its parent by itself and
  nothing needs a tracer argument except the entry points (`run_agent`,
  `triage_failed_payments`), which take `tracer=None` like `db_path` and `now`.
- Outside a run, `span()` does nothing and costs almost nothing, so library
  code (`LLMClient`, the agent loop) can be instrumented unconditionally.
- When the run ends, the whole trace is written as **one JSON line** to
  `data/traces.jsonl` (or `$TRACES_PATH`). One line per run keeps a trace
  whole: a reader never sees half a run, and `show <run_id>` is a single
  lookup. The cost is that a process killed mid-run leaves no trace; the log
  still has the error.
- **Privacy.** Every attribute goes through `clean`: `agent_tools.redact`
  (emails, phone numbers), `agent_tools.redact_secrets` (API keys, bearer
  tokens) and a length cap. Prompts and tool results are not recorded at all;
  tool arguments are, redacted. See docs/privacy.md.
- **Tracing never breaks a run.** Writing the file, cleaning an attribute or
  building a span can fail; each failure is logged as a warning and the run
  carries on. Exceptions from the code being traced are recorded on the span
  and re-raised unchanged.

Attribute names follow the OpenTelemetry GenAI semantic conventions where one
exists (`gen_ai.usage.input_tokens`, `gen_ai.tool.name`, ...), so exporting to
real OpenTelemetry later is a mapping, not a redesign.

Read traces with `python -m merchant_ops.traces list` / `show <run_id>`.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from merchant_ops.agent_tools import redact, redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_TRACES = Path(__file__).resolve().parents[2] / "data" / "traces.jsonl"
FORMAT = 1

# Longest string kept in an attribute, and most items kept from a list.
# Traces are for debugging, not for storing payloads.
MAX_STR = 300
MAX_ITEMS = 20

# Span names used by the agent. `traces` totals model calls and tool calls by these.
AGENT, CHAT, TOOL, HTTP = "agent", "chat", "tool", "http"

# OpenTelemetry GenAI attribute names.
PROVIDER = "gen_ai.provider.name"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
FINISH_REASONS = "gen_ai.response.finish_reasons"
OPERATION = "gen_ai.operation.name"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
HTTP_STATUS = "http.response.status_code"
ERROR_TYPE = "error.type"


def resolve_traces_path(path: str | Path | None = None) -> Path:
    """Where traces go: explicit argument, then $TRACES_PATH, then DEFAULT_TRACES."""
    return Path(path or os.environ.get("TRACES_PATH") or DEFAULT_TRACES)


def clean(value: Any, _depth: int = 0) -> Any:
    """A JSON-safe copy of `value` with emails, phones and secrets masked and size capped."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if _depth < 3 and isinstance(value, (list, tuple)):
        return [clean(v, _depth + 1) for v in list(value)[:MAX_ITEMS]]
    if _depth < 3 and isinstance(value, dict):
        return {str(k): clean(v, _depth + 1) for k, v in list(value.items())[:MAX_ITEMS]}
    text = redact_secrets(redact(value if isinstance(value, str) else str(value)))
    return text if len(text) <= MAX_STR else text[:MAX_STR] + "…"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Span:
    """One timed step. Use `set(**attrs)` to add attributes and `fail()` to mark an error."""

    def __init__(self, trace: "_Trace", name: str, parent_id: str | None, attrs: dict):
        self.trace = trace
        self.name = name
        self.span_id = uuid.uuid4().hex[:16]
        self.parent_id = parent_id
        self.started_at = _utc_now()
        self._t0 = time.perf_counter()  # durations from the monotonic clock only
        self.duration_ms: float | None = None
        self.status = "ok"
        self.attributes: dict[str, Any] = {}
        self.set(**attrs)

    def set(self, **attrs: Any) -> None:
        for key, value in attrs.items():
            try:
                self.attributes[key] = clean(value)
            except Exception:  # never let a weird value break the traced code
                logger.warning("tracing: could not record attribute %r", key, exc_info=True)

    def fail(self, error_type: str, message: Any = None) -> None:
        self.status = "error"
        self.set(**{ERROR_TYPE: error_type})
        if message is not None:
            self.set(**{"error.message": message})

    def _finish(self) -> None:
        if self.duration_ms is None:
            self.duration_ms = round((time.perf_counter() - self._t0) * 1000, 3)

    def to_dict(self) -> dict:
        return {"span_id": self.span_id, "parent_id": self.parent_id, "name": self.name,
                "started_at": self.started_at,
                "start_ms": round((self._t0 - self.trace.root_t0) * 1000, 3),
                "duration_ms": self.duration_ms, "status": self.status,
                "attributes": self.attributes}


class _NoSpan:
    """What `span()` yields outside a run: accepts everything, records nothing."""

    span_id = None
    status = "ok"
    attributes: dict = {}

    def set(self, **attrs: Any) -> None:
        pass

    def fail(self, error_type: str, message: Any = None) -> None:
        pass


NO_SPAN = _NoSpan()


class _Trace:
    def __init__(self) -> None:
        self.run_id = uuid.uuid4().hex
        self.root_t0 = time.perf_counter()
        self.spans: list[Span] = []

    def new_span(self, name: str, parent_id: str | None, attrs: dict) -> Span:
        s = Span(self, name, parent_id, attrs)
        self.spans.append(s)
        return s


# (trace, current span) for the code running now; None outside a run.
_current: contextvars.ContextVar[tuple[_Trace, Span] | None] = \
    contextvars.ContextVar("merchant_ops_trace", default=None)


def current_run_id() -> str | None:
    """The run ID of the trace being recorded, or None outside a run."""
    state = _current.get()
    return state[0].run_id if state else None


def current_span() -> Span | _NoSpan:
    """The innermost open span, or a no-op span outside a run."""
    state = _current.get()
    return state[1] if state else NO_SPAN


@contextmanager
def _opened(make) -> Iterator[Span | _NoSpan]:
    """Open the span `make()` builds, make it current, and always finish it.

    If building the span fails, the body still runs (with a no-op span).
    """
    try:
        trace, s = make()
        token = _current.set((trace, s))
    except Exception:
        logger.warning("tracing: could not start a span", exc_info=True)
        yield NO_SPAN
        return
    try:
        yield s
    except BaseException as exc:
        try:
            s.fail(type(exc).__name__, str(exc))
        except Exception:
            logger.warning("tracing: could not record an error", exc_info=True)
        raise
    finally:
        s._finish()
        _current.reset(token)


def span(name: str, **attrs: Any):
    """Context manager: a child of the current span. Does nothing outside a run."""
    state = _current.get()
    if state is None:
        return _nothing()

    def make():
        trace, parent = state
        return trace, trace.new_span(name, parent.span_id, attrs)
    return _opened(make)


@contextmanager
def _nothing() -> Iterator[_NoSpan]:
    yield NO_SPAN


class Tracer:
    """Starts runs and appends each finished one to a JSON-lines file."""

    def __init__(self, path: str | Path | None = None):
        self.path = resolve_traces_path(path)

    @contextmanager
    def run(self, name: str, **attrs: Any) -> Iterator[Span | _NoSpan]:
        """A new trace whose root span is `name`, written when the block ends.

        Inside a run already, this is just a child span: a triage run that calls
        `run_agent` gives one trace, not two.
        """
        if _current.get() is not None:
            with span(name, **attrs) as s:
                yield s
            return
        holder: list[_Trace] = []

        def make():
            trace = _Trace()
            holder.append(trace)
            return trace, trace.new_span(name, None, attrs)
        try:
            with _opened(make) as root:
                yield root
        finally:
            if holder:
                self._safe_export(holder[0])

    def _safe_export(self, trace: _Trace) -> None:
        try:
            self.export(record(trace))
        except Exception:  # telemetry must never break the thing it measures
            logger.warning("tracing: could not write trace %s", trace.run_id, exc_info=True)

    def export(self, rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), default=str)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")  # one write per run, so lines don't interleave


class MemoryTracer(Tracer):
    """Keeps finished traces in `.records` instead of a file (tests, evals)."""

    def __init__(self) -> None:
        self.path = None
        self.records: list[dict] = []

    def export(self, rec: dict) -> None:
        self.records.append(rec)


class NullTracer(Tracer):
    """Records spans (so a run still gets a run ID) but writes nothing. The default."""

    def __init__(self) -> None:
        self.path = None

    def export(self, rec: dict) -> None:
        pass


def start_run(name: str, tracer: Tracer | None = None, **attrs: Any):
    """`tracer.run(name)`, with `None` meaning a NullTracer (or the enclosing run)."""
    return (tracer or NullTracer()).run(name, **attrs)


def totals(spans: list[dict]) -> dict:
    """Model calls, tool calls and token counts over a trace's spans."""
    def tokens(key: str) -> int:
        return sum(s["attributes"].get(key) or 0 for s in spans
                   if s["name"] == CHAT and isinstance(s["attributes"].get(key), int))
    return {"model_calls": sum(s["name"] == CHAT for s in spans),
            "tool_calls": sum(s["name"] == TOOL for s in spans),
            "input_tokens": tokens(INPUT_TOKENS), "output_tokens": tokens(OUTPUT_TOKENS)}


def record(trace: _Trace) -> dict:
    """The JSON line for a finished trace: run summary first, then every span."""
    spans = [s.to_dict() for s in trace.spans]
    root = spans[0]
    return {"format": FORMAT, "run_id": trace.run_id, "name": root["name"],
            "started_at": root["started_at"], "duration_ms": root["duration_ms"],
            "status": root["status"], "totals": totals(spans), "spans": spans}


def response_attributes(response: Any) -> dict:
    """Span attributes from an OpenAI-style chat response: provider, model, tokens."""
    if not isinstance(response, dict):
        return {}
    attrs: dict[str, Any] = {}
    if response.get("_provider"):
        attrs[PROVIDER] = response["_provider"]
    if response.get("model"):
        attrs[RESPONSE_MODEL] = response["model"]
    usage = response.get("usage")
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            attrs[INPUT_TOKENS] = usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            attrs[OUTPUT_TOKENS] = usage["completion_tokens"]
    try:
        choice = response["choices"][0]
        if choice.get("finish_reason"):
            attrs[FINISH_REASONS] = [choice["finish_reason"]]
        attrs["tool_calls"] = len(choice["message"].get("tool_calls") or [])
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    return attrs
