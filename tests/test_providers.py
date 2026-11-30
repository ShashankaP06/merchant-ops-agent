import pytest

from merchant_ops.providers import AllProvidersFailed, LLMClient, Provider

OK = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}


def make_client(responses):
    """responses: dict provider_name -> list of status codes returned in order."""
    calls = []

    def transport(url, headers, body, timeout):
        name = "groq" if "groq" in url else "gemini" if "google" in url else "ollama"
        calls.append(name)
        status = responses[name].pop(0)
        return status, (dict(OK) if status == 200 else {"error": "x"})

    providers = [
        Provider("groq", "https://api.groq.com/openai/v1", "m", "k1"),
        Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "m", "k2"),
        Provider("ollama", "http://localhost:11434/v1", "m", requires_key=False),
    ]
    return LLMClient(providers=providers, transport=transport, sleep=lambda s: None), calls


def test_first_provider_success():
    client, calls = make_client({"groq": [200]})
    assert client.chat([{"role": "user", "content": "x"}])["_provider"] == "groq"
    assert calls == ["groq"]


def test_retries_on_429_then_succeeds():
    client, calls = make_client({"groq": [429, 200]})
    assert client.chat([])["_provider"] == "groq"
    assert calls == ["groq", "groq"]


def test_falls_back_after_retries_exhausted():
    client, calls = make_client({"groq": [429, 429, 429], "gemini": [200]})
    assert client.chat([])["_provider"] == "gemini"
    assert calls == ["groq"] * 3 + ["gemini"]


def test_non_retryable_error_skips_straight_to_next():
    client, calls = make_client({"groq": [401], "gemini": [500, 200]})
    assert client.chat([])["_provider"] == "gemini"
    assert calls == ["groq", "gemini", "gemini"]


def test_all_fail_raises_with_reasons():
    client, _ = make_client({"groq": [401], "gemini": [403], "ollama": [0]})
    with pytest.raises(AllProvidersFailed, match="groq: HTTP 401"):
        client.chat([])


def test_providers_without_keys_are_skipped():
    calls = []

    def transport(url, *a):
        calls.append(url)
        return 200, dict(OK)

    client = LLMClient(providers=[Provider("groq", "https://g", "m", api_key=None),
                                  Provider("ollama", "http://o", "m", requires_key=False)],
                       transport=transport)
    assert client.chat([])["_provider"] == "ollama"
    assert calls == ["http://o/chat/completions"]
