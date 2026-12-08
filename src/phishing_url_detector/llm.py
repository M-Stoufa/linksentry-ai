"""LLM provider adapter for generative-AI explanations.

This module provides a replaceable server-side adapter for LLM providers.
Tests must mock the provider; tests must not require paid API calls.

Privacy boundary (project plan Section 6.4): the provider receives only the
verdict, score, band, model version, extracted lexical feature values, and at
most the registrable domain. It never receives the full URL, path, or query.
"""

from __future__ import annotations

import asyncio
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_EXPLANATION_CHARS = 4000
MAX_ERROR_CHARS = 500


@dataclass(frozen=True)
class ExplanationContext:
    """Structured context passed to the LLM for explanation generation.

    Per privacy rule (Section 6.4): never send full URL, path, or query.
    Only structured features, verdict, score, band, model version, and
    registrable domain.
    """

    prediction: Literal["phishing", "legitimate"]
    model_score: float
    band: Literal["likely_legitimate", "suspicious", "likely_phishing"]
    model_version: str
    features: dict[str, float | int | bool]
    registrable_domain: str | None = None


class ExplanationResult(BaseModel):
    """Result from the LLM explanation service."""

    status: Literal["complete", "unavailable", "failed"]
    text: str | None = None
    provider: str
    model: str
    error: str | None = None


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider identifier."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier."""
        pass

    @property
    def is_live(self) -> bool:
        """Whether this provider is configured for real external generation.

        Mock providers and providers without usable credentials must return
        False so the UI never presents them as a live AI.
        """
        return False

    @abstractmethod
    async def explain(self, context: ExplanationContext) -> ExplanationResult:
        """Generate an explanation for the given context."""
        pass

    async def close(self) -> None:
        """Release provider resources. Default is a no-op."""
        return None


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing. Returns a canned response."""

    def __init__(self, response_text: str | None = None):
        self._response_text = response_text or (
            "This is a mock explanation. The classifier predicted {prediction} "
            "with a model score of {model_score:.2f}. Key indicators include "
            "URL length, entropy, and hostname structure."
        )

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "mock-model"

    async def explain(self, context: ExplanationContext) -> ExplanationResult:
        text = self._response_text.format(
            prediction=context.prediction,
            model_score=context.model_score,
            band=context.band,
        )
        return ExplanationResult(
            status="complete",
            text=text,
            provider=self.provider_name,
            model=self.model_name,
        )


class GeminiProvider(LLMProvider):
    """Google Gemini provider using the current Google Gen AI SDK.

    The legacy ``google-generativeai`` package reached end of support on
    2025-11-30; this adapter uses ``google-genai`` (``from google import genai``).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: float = 10.0,
    ):
        self._api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self._model = model
        self._timeout = timeout_seconds
        self._client: Any | None = None

    @property
    def provider_name(self) -> str:
        return "google"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_live(self) -> bool:
        return bool(self._api_key)

    async def _get_client(self) -> Any:
        """Lazy-initialize the Gemini client."""
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError("google-genai package not installed") from exc
            if not self._api_key:
                raise ValueError("GEMINI_API_KEY not set")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _build_prompt(self, context: ExplanationContext) -> str:
        """Build the prompt for the LLM with structured context only."""
        features_str = "\n".join(f"- {k}: {v}" for k, v in sorted(context.features.items()))

        domain_info = ""
        if context.registrable_domain:
            domain_info = f"\n- Registrable domain: {context.registrable_domain}"

        return (
            "You are a cybersecurity assistant explaining a phishing URL "
            "classification result.\n\n"
            "**Classification Result:**\n"
            f"- Prediction: {context.prediction}\n"
            f"- Model score: {context.model_score:.3f}\n"
            f"- Risk band: {context.band}\n"
            f"- Model version: {context.model_version}{domain_info}\n\n"
            "**Extracted URL Features:**\n"
            f"{features_str}\n\n"
            "**Your Task:**\n"
            "Explain in plain language why the classifier produced this result. "
            "Follow these rules:\n"
            "1. Explain the most relevant observed URL indicators from the "
            "features above.\n"
            "2. Distinguish model evidence from general cybersecurity advice.\n"
            "3. State uncertainty and the possibility of false "
            "positives/false negatives.\n"
            "4. Recommend safe user behavior (e.g., not entering credentials "
            "on unverified pages).\n"
            "5. NEVER claim to have visited, scanned, or verified the website.\n"
            "6. NEVER fabricate WHOIS, DNS, SSL, webpage, or reputation facts.\n"
            "7. NEVER change the ML class, score, or band.\n"
            "8. Keep the explanation concise (3-5 sentences).\n\n"
            "**Response format:** Plain text explanation only, no markdown, no JSON."
        )

    async def explain(self, context: ExplanationContext) -> ExplanationResult:
        try:
            client = await self._get_client()
            prompt = self._build_prompt(context)
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
                ),
                timeout=self._timeout,
            )
            text = response.text.strip() if response.text else None

            if not text:
                return ExplanationResult(
                    status="failed",
                    provider=self.provider_name,
                    model=self.model_name,
                    error="Empty response from Gemini",
                )

            return ExplanationResult(
                status="complete",
                text=text[:MAX_EXPLANATION_CHARS],
                provider=self.provider_name,
                model=self.model_name,
            )

        except TimeoutError:
            logger.warning("gemini_request_timed_out")
            return ExplanationResult(
                status="unavailable",
                provider=self.provider_name,
                model=self.model_name,
                error="Request timed out",
            )
        except Exception as exc:
            logger.exception("gemini_explanation_failed")
            return ExplanationResult(
                status="failed",
                provider=self.provider_name,
                model=self.model_name,
                error=str(exc)[:MAX_ERROR_CHARS],
            )

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is None:
            return
        try:
            await client.aio.aclose()
        except Exception:
            logger.warning("gemini_client_close_failed")


def get_llm_provider(
    provider: str = "gemini",
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float = 10.0,
) -> LLMProvider | None:
    """Factory function to get an LLM provider instance.

    Args:
        provider: Provider name ("gemini", "mock", or "none")
        api_key: API key for the provider (or from env)
        model: Model name override
        timeout_seconds: Per-request timeout

    Returns:
        LLMProvider instance or None if provider is "none"
    """
    if provider == "none":
        return None

    if provider == "mock":
        return MockLLMProvider()

    if provider == "gemini":
        return GeminiProvider(
            api_key=api_key,
            model=model or DEFAULT_GEMINI_MODEL,
            timeout_seconds=timeout_seconds,
        )

    raise ValueError(f"Unknown LLM provider: {provider}")
