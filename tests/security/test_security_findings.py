"""Security regression tests for LinkSentry AI findings.

These tests verify fixes for the confirmed security findings:
1. Auth fail-open: protected routes must reject when API_KEY is unset
2. OpenAPI exposure: /openapi.json should be disabled by default
3. History pagination: bounds checking with 4xx responses
4. Request-size: streaming limit enforced before full buffering
5. CSRF protection: browser form requires valid token
6. URL privacy: path tokens redacted, not just query values
7. HTML escaping: URLs and history render as text
8. Security headers: CSP, framing, content-type sniffing protection
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.middleware.body_limit import RequestBodyLimitMiddleware

from phishing_url_detector.api import create_app
from phishing_url_detector.artifact import Model
from phishing_url_detector.config import Settings
from phishing_url_detector.features import FEATURE_NAMES
from phishing_url_detector.llm import (
    ExplanationContext,
    ExplanationResult,
    LLMProvider,
    MockLLMProvider,
)


def make_test_model(tmp_path: Path) -> Model:
    """Create a minimal test model."""
    payload = {
        "features": list(FEATURE_NAMES),
        "feature_schema_version": "url-lexical-v2",
        "means": [0.0] * len(FEATURE_NAMES),
        "scales": [1.0] * len(FEATURE_NAMES),
        "coefficients": [0.01] * len(FEATURE_NAMES),
        "intercept": -1.0,
        "threshold": 0.5,
        "bands": {"low": 0.4, "high": 0.7},
        "version": "test-1",
    }
    path = tmp_path / "model.json"
    from phishing_url_detector.artifact import load_model, save_model

    save_model(path, payload)
    return load_model(path)


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Build deterministic settings without reading an ambient .env file."""
    values: dict[str, Any] = {
        "app_env": "test",
        "api_key": "test-secret",
        "database_path": tmp_path / "predictions.db",
        "llm_provider": "none",
        "gemini_api_key": "",
        "openapi_enabled": False,
        "_env_file": None,
    }
    values.update(overrides)
    return Settings(**values)


def build_app(
    tmp_path: Path,
    model: Model,
    provider: LLMProvider | None = None,
    **overrides: Any,
) -> Any:
    return create_app(make_settings(tmp_path, **overrides), model, provider or MockLLMProvider())


async def invoke_asgi(
    app: Any,
    path: str,
    chunks: list[bytes],
    headers: dict[str, str],
) -> tuple[int, bytes]:
    """Call an ASGI app directly so chunked/no-length bodies can be tested."""
    messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (key.lower().encode("latin-1"), value.encode("latin-1"))
            for key, value in headers.items()
        ],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }
    await app(scope, receive, send)
    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    return int(start["status"]), body


class RecordingLLMProvider(LLMProvider):
    """Records every context handed to the explanation provider."""

    def __init__(self) -> None:
        self.contexts: list[ExplanationContext] = []

    @property
    def provider_name(self) -> str:
        return "recording"

    @property
    def model_name(self) -> str:
        return "recording-model"

    async def explain(self, context: ExplanationContext) -> ExplanationResult:
        self.contexts.append(context)
        return ExplanationResult(
            status="complete",
            text="recorded explanation",
            provider=self.provider_name,
            model=self.model_name,
        )


# --- Test fixtures ---


@pytest.fixture
def model(tmp_path: Path) -> Model:
    return make_test_model(tmp_path)


@pytest.fixture
def api_with_key(model: Model, tmp_path: Path) -> Any:
    """Test client with API key configured (local dev mode)."""
    app = build_app(tmp_path, model)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def api_without_key(model: Model, tmp_path: Path) -> Any:
    """Test client WITHOUT API key configured (production-like)."""
    app = build_app(tmp_path, model, api_key="")
    with TestClient(app) as client:
        yield client


@pytest.fixture
def api_with_small_limit(model: Model, tmp_path: Path) -> Any:
    """Test client with a 1 KiB request cap to keep oversized bodies small."""
    app = build_app(tmp_path, model, max_request_bytes=1024)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def api_openapi_enabled(model: Model, tmp_path: Path) -> Any:
    """Test client with the OpenAPI schema explicitly enabled."""
    app = build_app(tmp_path, model, openapi_enabled=True)
    with TestClient(app) as client:
        yield client


# --- 1. Auth fail-open tests ---


class TestAuthFailClosed:
    """Protected routes must fail closed when API_KEY is unset."""

    def test_metrics_requires_key_when_unset(self, api_without_key: TestClient) -> None:
        response = api_without_key.get("/metrics")
        assert response.status_code == 401
        assert response.json()["detail"] == "API key not configured on server"

    def test_predict_requires_key_when_unset(self, api_without_key: TestClient) -> None:
        response = api_without_key.post(
            "/api/v1/predict", json={"url": "https://example.org/login"}
        )
        assert response.status_code == 401

    def test_batch_predict_requires_key_when_unset(self, api_without_key: TestClient) -> None:
        response = api_without_key.post(
            "/api/v1/batch-predict", json={"urls": ["https://example.org/login"]}
        )
        assert response.status_code == 401

    def test_explain_requires_key_when_unset(self, api_without_key: TestClient) -> None:
        response = api_without_key.post(
            "/api/v1/explain", json={"url": "https://example.org/login"}
        )
        assert response.status_code == 401

    def test_metrics_accepts_correct_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/metrics", headers={"X-API-Key": "test-secret"})
        assert response.status_code == 200
        assert "requests_total" in response.text

    def test_predict_accepts_correct_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "https://example.org/login"},
        )
        assert response.status_code == 200
        assert response.json()["prediction"] in {"phishing", "legitimate"}

    def test_batch_predict_accepts_correct_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/batch-predict",
            headers={"X-API-Key": "test-secret"},
            json={"urls": ["https://example.org/login"]},
        )
        assert response.status_code == 200
        assert len(response.json()["predictions"]) == 1

    def test_explain_accepts_correct_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/explain",
            headers={"X-API-Key": "test-secret"},
            json={"url": "https://example.org/login"},
        )
        assert response.status_code == 200
        assert response.json()["explanation"]["provider"] == "mock"

    def test_metrics_rejects_wrong_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/metrics", headers={"X-API-Key": "wrong-secret"})
        assert response.status_code == 401

    def test_predict_rejects_wrong_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "wrong-secret"},
            json={"url": "https://example.org/login"},
        )
        assert response.status_code == 401

    def test_batch_predict_rejects_wrong_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/batch-predict",
            headers={"X-API-Key": "wrong-secret"},
            json={"urls": ["https://example.org/login"]},
        )
        assert response.status_code == 401

    def test_explain_rejects_wrong_key_when_set(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/explain",
            headers={"X-API-Key": "wrong-secret"},
            json={"url": "https://example.org/login"},
        )
        assert response.status_code == 401


# --- 2. OpenAPI exposure tests ---


class TestOpenAPIExposure:
    """OpenAPI schema should be opt-in, not exposed by default."""

    def test_openapi_json_disabled_by_default(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/openapi.json").status_code == 404

    def test_docs_disabled_by_default(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/docs").status_code == 404

    def test_redoc_disabled_by_default(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/redoc").status_code == 404

    def test_openapi_json_enabled_explicitly(self, api_openapi_enabled: TestClient) -> None:
        response = api_openapi_enabled.get("/openapi.json")
        assert response.status_code == 200
        assert response.json()["info"]["title"] == "PhishingURLDetector"

    def test_docs_enabled_explicitly(self, api_openapi_enabled: TestClient) -> None:
        assert api_openapi_enabled.get("/docs").status_code == 200

    def test_redoc_enabled_explicitly(self, api_openapi_enabled: TestClient) -> None:
        assert api_openapi_enabled.get("/redoc").status_code == 200

    def test_ambient_env_cannot_override_explicit_false(
        self, monkeypatch: pytest.MonkeyPatch, model: Model, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("OPENAPI_ENABLED", "1")
        config = make_settings(tmp_path, openapi_enabled=False)
        app = create_app(config, model, MockLLMProvider())
        with TestClient(app) as client:
            assert client.get("/openapi.json").status_code == 404

    def test_env_var_enables_openapi(
        self, monkeypatch: pytest.MonkeyPatch, model: Model, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("OPENAPI_ENABLED", "1")
        config = Settings(
            _env_file=None,
            app_env="test",
            api_key="test-secret",
            database_path=tmp_path / "predictions.db",
        )
        assert config.openapi_enabled is True
        app = create_app(config, model, MockLLMProvider())
        with TestClient(app) as client:
            assert client.get("/openapi.json").status_code == 200


# --- 3. History pagination bounds tests ---


class TestHistoryPaginationBounds:
    """History pagination must be bounded and reject invalid values with 4xx."""

    def test_history_default_limit(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/history").status_code == 200

    def test_history_limit_1_works(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/history?limit=1").status_code == 200

    def test_history_limit_100_works(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/history?limit=100").status_code == 200

    @pytest.mark.parametrize("limit", [0, -1, 101, 999999999])
    def test_history_invalid_limits_rejected(self, api_with_key: TestClient, limit: int) -> None:
        response = api_with_key.get(f"/history?limit={limit}")
        assert response.status_code == 400
        assert "limit" in response.json()["detail"].lower()

    def test_history_limit_non_integer_rejected(self, api_with_key: TestClient) -> None:
        assert api_with_key.get("/history?limit=abc").status_code == 422

    def test_history_limit_limits_rendered_rows(self, api_with_key: TestClient) -> None:
        for index in range(3):
            response = api_with_key.post(
                "/api/v1/predict",
                headers={"X-API-Key": "test-secret"},
                json={"url": f"https://example.org/login-{index}"},
            )
            assert response.status_code == 200
        response = api_with_key.get("/history?limit=2")
        assert response.status_code == 200
        assert response.text.count('class="url-cell"') == 2


# --- 4. Streaming request-size middleware tests ---


class TestRequestSizeLimit:
    """Request body limits enforced while streaming, covering form submissions."""

    def test_api_content_length_over_limit_rejected(self, api_with_small_limit: TestClient) -> None:
        response = api_with_small_limit.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "https://example.org/" + "a" * 2000},
        )
        assert response.status_code == 413
        assert "too large" in response.text.lower()

    def test_api_chunked_body_without_content_length_rejected(
        self, model: Model, tmp_path: Path
    ) -> None:
        app = build_app(tmp_path, model, max_request_bytes=1024)
        status, body = asyncio.run(
            invoke_asgi(
                app,
                "/api/v1/predict",
                [b"x" * 512, b"x" * 513],
                {
                    "content-type": "application/json",
                    "x-api-key": "test-secret",
                    "transfer-encoding": "chunked",
                },
            )
        )
        assert status == 413
        assert b"too large" in body.lower()

    def test_api_inaccurate_content_length_rejected(self, model: Model, tmp_path: Path) -> None:
        app = build_app(tmp_path, model, max_request_bytes=1024)
        status, body = asyncio.run(
            invoke_asgi(
                app,
                "/api/v1/predict",
                [b"x" * 512, b"x" * 513],
                {
                    "content-type": "application/json",
                    "x-api-key": "test-secret",
                    "content-length": "10",
                },
            )
        )
        assert status == 413
        assert b"too large" in body.lower()

    def test_api_overstated_content_length_rejected_before_body(
        self, model: Model, tmp_path: Path
    ) -> None:
        app = build_app(tmp_path, model, max_request_bytes=1024)
        status, body = asyncio.run(
            invoke_asgi(
                app,
                "/api/v1/predict",
                [b"{}"],
                {
                    "content-type": "application/json",
                    "x-api-key": "test-secret",
                    "content-length": "2000",
                },
            )
        )
        assert status == 413
        assert b"too large" in body.lower()

    def test_form_chunked_body_without_content_length_rejected(
        self, model: Model, tmp_path: Path
    ) -> None:
        app = build_app(tmp_path, model, max_request_bytes=1024)
        status, body = asyncio.run(
            invoke_asgi(
                app,
                "/predict",
                [b"x" * 512, b"x" * 513],
                {
                    "content-type": "application/x-www-form-urlencoded",
                    "transfer-encoding": "chunked",
                },
            )
        )
        assert status == 413
        assert b"too large" in body.lower()

    def test_form_over_limit_with_valid_csrf_returns_413(
        self, api_with_small_limit: TestClient
    ) -> None:
        index = api_with_small_limit.get("/")
        token = index.cookies.get("csrf_token")
        assert token is not None
        response = api_with_small_limit.post(
            "/predict",
            data={"url": "https://example.org/" + "a" * 5000, "csrf_token": token},
        )
        assert response.status_code == 413
        assert "too large" in response.text.lower()

    def test_middleware_stops_before_full_body_reaches_handler(self) -> None:
        handler_completed = False
        received = 0

        async def downstream(scope: Any, receive: Any, send: Any) -> None:
            nonlocal handler_completed, received
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    break
                received += len(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            handler_completed = True
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/plain")],
                }
            )
            await send({"type": "http.response.body", "body": b"ok"})

        app = RequestBodyLimitMiddleware(downstream, max_body_size=1024)
        status, body = asyncio.run(
            invoke_asgi(
                app,
                "/api/v1/predict",
                [b"x" * 700, b"x" * 700],
                {"content-type": "application/json"},
            )
        )
        assert status == 413
        assert b"too large" in body.lower()
        assert handler_completed is False
        assert received == 700


# --- 5. CSRF protection tests ---


class TestCSRFProtection:
    """Browser form requires a matching CSRF cookie and form token."""

    def test_index_includes_hidden_csrf_field(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/")
        cookie = response.cookies.get("csrf_token")
        assert cookie is not None
        match = re.search(r'<input type="hidden" name="csrf_token" value="([^"]+)">', response.text)
        assert match is not None
        assert match.group(1) == cookie

    def test_missing_token_returns_403_not_422(self, api_with_key: TestClient) -> None:
        response = api_with_key.post("/predict", data={"url": "https://example.org/login"})
        assert response.status_code == 403
        assert "Invalid CSRF token" in response.text

    def test_invalid_token_returns_403(self, api_with_key: TestClient) -> None:
        api_with_key.get("/")
        response = api_with_key.post(
            "/predict",
            data={"url": "https://example.org/login", "csrf_token": "wrong-token"},
        )
        assert response.status_code == 403
        assert "Invalid CSRF token" in response.text

    def test_form_token_without_cookie_returns_403(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/predict",
            data={"url": "https://example.org/login", "csrf_token": "token-without-cookie"},
        )
        assert response.status_code == 403

    def test_valid_cookie_and_form_token_returns_200(self, api_with_key: TestClient) -> None:
        index = api_with_key.get("/")
        token = index.cookies.get("csrf_token")
        assert token is not None
        response = api_with_key.post(
            "/predict",
            data={"url": "https://example.org/login", "csrf_token": token},
        )
        assert response.status_code == 200
        assert "example.org" in response.text

    def test_403_response_contains_usable_csrf_token(self, api_with_key: TestClient) -> None:
        response = api_with_key.post("/predict", data={"url": "https://example.org/login"})
        assert response.status_code == 403
        token = response.cookies.get("csrf_token")
        assert token is not None
        assert f'value="{token}"' in response.text

    def test_model_unavailable_503_page_keeps_csrf_token(self, tmp_path: Path) -> None:
        settings = make_settings(tmp_path, model_path=tmp_path / "missing.joblib")
        app = create_app(settings, None, MockLLMProvider())
        with TestClient(app) as client:
            index = client.get("/")
            token = index.cookies.get("csrf_token")
            assert token is not None
            response = client.post(
                "/predict",
                data={"url": "https://example.org/login", "csrf_token": token},
            )
            assert response.status_code == 503
            assert "Model unavailable" in response.text
            refreshed = response.cookies.get("csrf_token")
            assert refreshed is not None
            assert f'value="{refreshed}"' in response.text


# --- 6. URL privacy / path redaction tests ---


class TestURLPrivacy:
    """Secret-like tokens in paths should be redacted, not just query values."""

    def test_redact_url_removes_query_values(self) -> None:
        from phishing_url_detector.features import redact_url

        assert (
            redact_url("https://example.org/login?token=SECRET&user=alice")
            == "https://example.org/login?token=REDACTED&user=REDACTED"
        )

    def test_redact_url_preserves_path_structure(self) -> None:
        from phishing_url_detector.features import redact_url

        assert redact_url("https://example.org/login") == "https://example.org/login"

    def test_redact_url_redacts_path_tokens(self) -> None:
        from phishing_url_detector.features import redact_url

        assert (
            redact_url("https://example.org/reset/SECRET_TOKEN_12345")
            == "https://example.org/reset/REDACTED"
        )
        assert (
            redact_url("https://example.org/reset/eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9")
            == "https://example.org/reset/REDACTED"
        )
        assert (
            redact_url("https://example.org/reset/0123456789abcdef0123456789abcdef")
            == "https://example.org/reset/REDACTED"
        )
        assert (
            redact_url("https://example.org/path/normal_segment")
            == "https://example.org/path/normal_segment"
        )


# --- 7. HTML escaping tests ---


class TestHTMLEscaping:
    """Submitted URLs and history values render as text, not executable markup."""

    def test_result_page_escapes_script_in_path(self, api_with_key: TestClient) -> None:
        index = api_with_key.get("/")
        token = index.cookies.get("csrf_token")
        assert token is not None
        response = api_with_key.post(
            "/predict",
            data={
                "url": "https://example.org/<script>alert(1)</script>",
                "csrf_token": token,
            },
        )
        assert response.status_code == 200
        assert "<script>" not in response.text
        assert "&lt;script&gt;" in response.text

    def test_history_page_escapes_stored_urls(self, api_with_key: TestClient) -> None:
        index = api_with_key.get("/")
        token = index.cookies.get("csrf_token")
        assert token is not None
        prediction = api_with_key.post(
            "/predict",
            data={"url": "https://example.org/<b>bold</b>", "csrf_token": token},
        )
        assert prediction.status_code == 200
        response = api_with_key.get("/history")
        assert response.status_code == 200
        assert "<b>" not in response.text
        assert "&lt;b&gt;" in response.text
        assert "bold" in response.text


# --- 8. Security headers tests ---


class TestSecurityHeaders:
    """Response hardening headers present."""

    def test_csp_header_blocks_inline_scripts(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/")
        csp = response.headers.get("content-security-policy")
        assert csp is not None
        script_directive = next(
            part.strip() for part in csp.split(";") if part.strip().startswith("script-src")
        )
        assert script_directive == "script-src 'none'"
        assert "unsafe-inline" not in script_directive

    def test_x_content_type_options_header(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/")
        assert response.headers.get("x-content-type-options") == "nosniff"

    def test_x_frame_options_header(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/")
        assert response.headers.get("x-frame-options") == "DENY"

    def test_referrer_policy_header(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/")
        assert response.headers.get("referrer-policy") == "strict-origin-when-cross-origin"

    def test_permissions_policy_header(self, api_with_key: TestClient) -> None:
        response = api_with_key.get("/")
        policy = response.headers.get("permissions-policy")
        assert policy is not None
        assert "camera=()" in policy
        assert "microphone=()" in policy


# --- 9. Additional boundary tests ---


class TestBoundaryConditions:
    """Review adjacent risks: malformed URLs, length boundaries, etc."""

    def test_malformed_url_rejected(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "not-a-url"},
        )
        assert response.status_code == 422

    def test_embedded_credentials_rejected(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "http://user:pass@example.org/"},
        )
        assert response.status_code == 422

    def test_max_url_length_enforced(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "https://example.org/" + "a" * 3000},
        )
        assert response.status_code == 422

    def test_ipv4_hostname_accepted(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "http://192.0.2.1/login"},
        )
        assert response.status_code == 200

    def test_ipv6_hostname_accepted(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "http://[2001:db8::1]/login"},
        )
        assert response.status_code == 200

    def test_idn_punycode_accepted(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "https://xn--example-9d0b.example/login"},
        )
        assert response.status_code == 200

    def test_batch_size_limit_enforced(self, api_with_key: TestClient) -> None:
        response = api_with_key.post(
            "/api/v1/batch-predict",
            headers={"X-API-Key": "test-secret"},
            json={"urls": ["https://example.org/"] * 101},
        )
        assert response.status_code == 413

    def test_sql_metacharacters_do_not_break_persistence(
        self, api_with_key: TestClient, tmp_path: Path
    ) -> None:
        response = api_with_key.post(
            "/api/v1/predict",
            headers={"X-API-Key": "test-secret"},
            json={"url": "https://example.org/login?next='OR'1'='1"},
        )
        assert response.status_code == 200
        with sqlite3.connect(tmp_path / "predictions.db") as connection:
            count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        assert count == 1

    def test_log_redaction_no_secrets(self, api_with_key: TestClient, tmp_path: Path) -> None:
        index = api_with_key.get("/")
        token = index.cookies.get("csrf_token")
        assert token is not None
        prediction = api_with_key.post(
            "/predict",
            data={"url": "https://example.org/login?token=SECRET", "csrf_token": token},
        )
        assert prediction.status_code == 200
        with sqlite3.connect(tmp_path / "predictions.db") as connection:
            row = connection.execute(
                "SELECT url_redacted FROM predictions ORDER BY id DESC LIMIT 1"
            ).fetchone()
        assert row is not None
        assert "SECRET" not in row[0]
        assert "REDACTED" in row[0]

    def test_default_bind_address_localhost(self) -> None:
        config = Settings(_env_file=None)
        assert config.api_host == "127.0.0.1"

    def test_unauthenticated_health_version_safe(self, api_without_key: TestClient) -> None:
        assert api_without_key.get("/health").status_code == 200
        assert api_without_key.get("/version").status_code == 200
        assert api_without_key.get("/version").json()["application"] == "1.0.0"


# --- 10. LLM privacy boundary ---


class TestLLMPrivacy:
    """The explanation provider must never receive the full URL, path, or query."""

    def test_provider_receives_only_structured_context(self, model: Model, tmp_path: Path) -> None:
        provider = RecordingLLMProvider()
        app = build_app(tmp_path, model, provider)
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/explain",
                headers={"X-API-Key": "test-secret"},
                json={"url": "https://example.org/secret-path?token=SECRETVALUE"},
            )
            assert response.status_code == 200
            assert response.json()["explanation"]["provider"] == "recording"

        assert len(provider.contexts) == 1
        context = provider.contexts[0]
        rendered = repr(context)
        assert context.registrable_domain == "example.org"
        assert "https://example.org" not in rendered
        assert "secret-path" not in rendered
        assert "SECRETVALUE" not in rendered
        assert set(context.features) == set(FEATURE_NAMES)
        assert all(not isinstance(value, str) for value in context.features.values())
