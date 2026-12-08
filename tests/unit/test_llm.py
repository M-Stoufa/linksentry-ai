"""Unit tests for the LLM provider adapter.

No test performs a live API call. The Gemini provider is exercised with a fake
client so the privacy boundary and failure states stay covered in CI.
"""

from __future__ import annotations

import asyncio
from dataclasses import fields

import pytest

from phishing_url_detector.llm import (
    DEFAULT_GEMINI_MODEL,
    MAX_ERROR_CHARS,
    MAX_EXPLANATION_CHARS,
    ExplanationContext,
    GeminiProvider,
    MockLLMProvider,
    get_llm_provider,
)


def context(**overrides: object) -> ExplanationContext:
    values: dict[str, object] = {
        "prediction": "phishing",
        "model_score": 0.91,
        "band": "likely_phishing",
        "model_version": "test-1",
        "features": {"url_length": 42.0, "uses_https": 1.0, "digit_ratio": 0.12},
        "registrable_domain": "example.com",
    }
    values.update(overrides)
    return ExplanationContext(**values)  # type: ignore[arg-type]


class _FakeResponse:
    def __init__(self, text: str | None):
        self.text = text


class _FakeModels:
    def __init__(self, text: str | None = None, error: Exception | None = None, delay: float = 0):
        self._text = text
        self._error = error
        self._delay = delay
        self.calls: list[dict[str, object]] = []

    async def generate_content(self, *, model: str, contents: str) -> _FakeResponse:
        self.calls.append({"model": model, "contents": contents})
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return _FakeResponse(self._text)


class _FakeAio:
    def __init__(self, models: _FakeModels):
        self.models = models
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _FakeClient:
    def __init__(self, models: _FakeModels):
        self.aio = _FakeAio(models)


def test_factory_none_returns_none() -> None:
    assert get_llm_provider("none") is None


def test_factory_mock_returns_complete_result() -> None:
    provider = get_llm_provider("mock")
    assert isinstance(provider, MockLLMProvider)
    result = asyncio.run(provider.explain(context()))
    assert result.status == "complete"
    assert result.provider == "mock"
    assert "phishing" in (result.text or "")


def test_factory_unknown_provider_raises() -> None:
    with pytest.raises(ValueError):
        get_llm_provider("unknown")


def test_factory_gemini_uses_requested_model_and_timeout() -> None:
    provider = get_llm_provider("gemini", api_key="dummy", model="test-model", timeout_seconds=3.5)
    assert isinstance(provider, GeminiProvider)
    assert provider.model_name == "test-model"
    assert provider._timeout == 3.5


def test_gemini_default_model_is_current() -> None:
    provider = GeminiProvider(api_key="dummy")
    assert provider.model_name == DEFAULT_GEMINI_MODEL


def test_context_has_no_url_field() -> None:
    names = {field.name for field in fields(ExplanationContext)}
    assert "url" not in names
    assert "path" not in names
    assert "query" not in names


def test_gemini_prompt_contains_only_structured_context() -> None:
    provider = GeminiProvider(api_key="dummy")
    prompt = provider._build_prompt(context())
    assert "example.com" in prompt
    assert "phishing" in prompt
    assert "url_length" in prompt
    # The provider never receives a URL, path, or query.
    assert "http://" not in prompt
    assert "https://" not in prompt
    assert "/account/reset" not in prompt
    assert "token=" not in prompt


def test_gemini_complete_response() -> None:
    models = _FakeModels(text="  A concise explanation.  ")
    provider = GeminiProvider(api_key="dummy", model="test-model")
    provider._client = _FakeClient(models)

    result = asyncio.run(provider.explain(context()))

    assert result.status == "complete"
    assert result.text == "A concise explanation."
    assert result.provider == "google"
    assert models.calls[0]["model"] == "test-model"
    assert "example.com" in str(models.calls[0]["contents"])


def test_gemini_empty_response_is_failed() -> None:
    provider = GeminiProvider(api_key="dummy")
    provider._client = _FakeClient(_FakeModels(text=""))

    result = asyncio.run(provider.explain(context()))

    assert result.status == "failed"
    assert result.text is None
    assert result.error == "Empty response from Gemini"


def test_gemini_long_response_is_truncated() -> None:
    provider = GeminiProvider(api_key="dummy")
    provider._client = _FakeClient(_FakeModels(text="x" * (MAX_EXPLANATION_CHARS + 50)))

    result = asyncio.run(provider.explain(context()))

    assert result.status == "complete"
    assert len(result.text or "") == MAX_EXPLANATION_CHARS


def test_gemini_error_is_reported_and_truncated() -> None:
    provider = GeminiProvider(api_key="dummy")
    provider._client = _FakeClient(_FakeModels(error=RuntimeError("y" * 1000)))

    result = asyncio.run(provider.explain(context()))

    assert result.status == "failed"
    assert len(result.error or "") == MAX_ERROR_CHARS


def test_gemini_timeout_is_unavailable() -> None:
    provider = GeminiProvider(api_key="dummy", timeout_seconds=0.01)
    provider._client = _FakeClient(_FakeModels(text="late", delay=0.2))

    result = asyncio.run(provider.explain(context()))

    assert result.status == "unavailable"
    assert result.error == "Request timed out"


def test_gemini_missing_key_is_failed() -> None:
    provider = GeminiProvider(api_key="")
    provider._api_key = ""

    result = asyncio.run(provider.explain(context()))

    assert result.status == "failed"
    assert result.error == "GEMINI_API_KEY not set"


def test_gemini_close_releases_client() -> None:
    models = _FakeModels(text="ok")
    client = _FakeClient(models)
    provider = GeminiProvider(api_key="dummy")
    provider._client = client

    asyncio.run(provider.close())

    assert client.aio.closed is True
    assert provider._client is None
