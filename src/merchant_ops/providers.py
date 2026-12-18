"""LLM provider layer with retry + fallback: Groq -> Gemini -> local Ollama.

All three speak the OpenAI-compatible `/chat/completions` API, so a single
standard-library client covers them; no vendor SDK, no lock-in.

The network call (`transport`) and the clock (`sleep`) are injected, so tests
can simulate 429s, outages and fallbacks in milliseconds without a network.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from merchant_ops import tracing

# Rate limits and transient server errors are worth retrying. Anything else
# (401 bad key, 403 forbidden, 400 bad request, connection refused) will not
# fix itself, so we move on to the next provider immediately.
RETRYABLE = frozenset({429, 500, 502, 503, 504})

Transport = Callable[[str, dict, dict, float], "tuple[int, dict]"]


class AllProvidersFailed(RuntimeError):
    """Every provider was skipped or failed. The message lists each reason."""


@dataclass
class Provider:
    name: str
    base_url: str
    model: str
    api_key: str | None = None
    requires_key: bool = True

    @property
    def available(self) -> bool:
        return bool(self.api_key) or not self.requires_key


def default_providers() -> list[Provider]:
    """Groq, then Gemini, then local Ollama. Keys/models come from env (or .env)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:  # python-dotenv is optional at runtime
        pass
    env = os.environ.get
    return [
        Provider("groq", "https://api.groq.com/openai/v1",
                 env("GROQ_MODEL", "openai/gpt-oss-20b"), env("GROQ_API_KEY")),
        Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                 env("GEMINI_MODEL", "gemini-2.5-flash"), env("GEMINI_API_KEY")),
        Provider("ollama", env("OLLAMA_URL", "http://localhost:11434/v1"),
                 env("OLLAMA_MODEL", "qwen3:4b"), requires_key=False),
    ]


def http_transport(url: str, headers: dict, body: dict, timeout: float) -> tuple[int, dict]:
    """POST JSON with urllib only. Returns (status, json); status 0 = no connection."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, _json(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, _json(e.read())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": str(e)}


def _json(raw: bytes) -> dict:
    try:
        return json.loads(raw or b"{}")
    except ValueError:
        return {"error": raw.decode(errors="replace")[:500]}


@dataclass
class LLMClient:
    providers: list[Provider] = field(default_factory=default_providers)
    transport: Transport = http_transport
    max_retries: int = 2          # retries per provider, so up to 3 attempts each
    backoff_s: float = 1.0        # wait backoff_s * 2**attempt between retries
    sleep: Callable[[float], Any] = time.sleep
    timeout_s: float = 60.0
    log: list[dict] = field(default_factory=list)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0) -> dict:
        """Send a chat request, falling back across providers. Adds `_provider`."""
        reasons: list[str] = []
        skipped: list[str] = []
        for p in self.providers:
            if not p.available:
                reasons.append(f"{p.name}: skipped (no API key)")
                self.log.append({"provider": p.name, "event": "skipped"})
                skipped.append(p.name)
                # Shown on the enclosing `chat` span (a no-op outside a traced run).
                tracing.current_span().set(skipped_providers=skipped)
                continue

            url = f"{p.base_url.rstrip('/')}/chat/completions"
            headers = {"Authorization": f"Bearer {p.api_key}"} if p.api_key else {}
            body: dict[str, Any] = {"model": p.model, "messages": messages,
                                    "temperature": temperature}
            if tools:
                body["tools"] = tools

            for attempt in range(self.max_retries + 1):
                # One span per HTTP attempt, so retries and fallbacks show in the trace.
                with tracing.span(tracing.HTTP, **{tracing.PROVIDER: p.name,
                                                   tracing.REQUEST_MODEL: p.model,
                                                   "attempt": attempt + 1}) as span:
                    status, data = self.transport(url, headers, body, self.timeout_s)
                    span.set(**{tracing.HTTP_STATUS: status})
                    if not 200 <= status < 300:
                        span.fail(f"http_{status}" if status else "connection_failed")
                self.log.append({"provider": p.name, "attempt": attempt + 1, "status": status})
                if 200 <= status < 300:
                    return {**data, "_provider": p.name}
                if status in RETRYABLE and attempt < self.max_retries:
                    self.sleep(self.backoff_s * 2 ** attempt)
                    continue
                reasons.append(f"{p.name}: " + (f"HTTP {status}" if status
                                                else "connection failed"))
                break

        raise AllProvidersFailed("; ".join(reasons) or "no providers configured")
