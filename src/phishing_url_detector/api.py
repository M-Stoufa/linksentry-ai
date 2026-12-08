"""Bounded FastAPI inference service with SQLite persistence and Jinja2 UI."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.body_limit import RequestBodyLimitMiddleware

from phishing_url_detector import __version__
from phishing_url_detector.artifact import Model, RFModel, load_any_model
from phishing_url_detector.config import Settings
from phishing_url_detector.database import Database, close_database, get_database
from phishing_url_detector.features import (
    MAX_URL_LENGTH,
    extract_features_dict,
    extract_registrable_domain,
    parse_url,
    redact_url,
)
from phishing_url_detector.llm import ExplanationContext, LLMProvider, get_llm_provider
from phishing_url_detector.reports import load_ui_reports

REQUESTS = Counter("requests_total", "HTTP requests", ["endpoint", "status"])
PREDICTIONS = Counter("predictions_total", "Predictions", ["classification"])
ERRORS = Counter("prediction_errors_total", "Inference failures")
LATENCY = Histogram("prediction_latency_seconds", "Inference latency")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {"level": record.levelname, "event": record.getMessage(), "logger": record.name}
        )


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


class PredictRequest(BaseModel):
    url: str = Field(min_length=1, max_length=MAX_URL_LENGTH)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parse_url(value)
        return value


class BatchRequest(BaseModel):
    urls: list[str] = Field(min_length=1)

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, values: list[str]) -> list[str]:
        for value in values:
            parse_url(value)
        return values


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictResponse(BaseModel):
    prediction: str
    model_score: float
    band: str
    model_version: str
    threshold: float
    top_contributing_features: list[FeatureContribution]


class BatchResponse(BaseModel):
    predictions: list[PredictResponse]


# Templates directory
TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _datetime_filter(timestamp: int) -> str:
    """Convert Unix timestamp to readable datetime string."""
    from datetime import datetime

    dt = datetime.fromtimestamp(timestamp, tz=UTC)
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def _llm_status(provider: LLMProvider | None) -> dict[str, Any]:
    """Describe the configured provider without claiming unverified liveness."""
    if provider is None:
        return {
            "provider": "none",
            "model": None,
            "ready": False,
            "label": "Not configured",
        }

    name = provider.provider_name
    model = provider.model_name

    if name == "mock":
        return {
            "provider": name,
            "model": model,
            "ready": False,
            "label": "Mock provider — tests only, not a live AI",
        }
    if name == "google":
        if provider.is_live:
            return {
                "provider": "gemini",
                "model": model,
                "ready": True,
                "label": f"Gemini configured ({model}); live call not verified",
            }
        return {
            "provider": "gemini",
            "model": model,
            "ready": False,
            "label": "Gemini selected but no usable API key",
        }
    return {
        "provider": name,
        "model": model,
        "ready": provider.is_live,
        "label": f"{name} ({model})" if model else name,
    }


templates.env.filters["datetime"] = _datetime_filter


def create_app(
    settings: Settings | None = None,
    model: Model | RFModel | None = None,
    llm_provider: LLMProvider | None = None,
) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)
    # OpenAPI schema is opt-in (OPENAPI_ENABLED=1) to avoid accidental exposure.
    app = FastAPI(
        title="PhishingURLDetector",
        version=__version__,
        docs_url="/docs" if settings.openapi_enabled else None,
        redoc_url="/redoc" if settings.openapi_enabled else None,
        openapi_url="/openapi.json" if settings.openapi_enabled else None,
    )
    # Streaming request-body cap: checks Content-Length when present and also
    # counts actual ASGI chunks, covering chunked and understated bodies.
    app.add_middleware(RequestBodyLimitMiddleware, max_body_size=settings.max_request_bytes)
    logger = logging.getLogger(__name__)

    # Load model
    try:
        active_model = model or load_any_model(Path(settings.model_path))
    except ValueError:
        active_model = None
        logger.warning("model_unavailable")

    # Initialize LLM provider
    active_llm_provider: LLMProvider | None = None
    if llm_provider is not None:
        # Explicit provider passed takes precedence
        active_llm_provider = llm_provider
    elif settings.llm_provider != "none":
        active_llm_provider = get_llm_provider(
            provider=settings.llm_provider,
            api_key=settings.gemini_api_key or None,
            model=settings.gemini_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "gemini" and not settings.gemini_api_key:
        logger.warning("gemini_api_key_missing")

    executor = ThreadPoolExecutor(max_workers=settings.max_concurrent_inference)
    capacity = asyncio.Semaphore(settings.max_concurrent_inference)
    llm_capacity = asyncio.Semaphore(settings.llm_max_concurrent)

    # Database connection (initialized on startup)
    db: Database | None = None

    @app.on_event("startup")
    async def startup() -> None:
        nonlocal db
        db = await get_database(settings.database_path)
        if active_model:
            artifact_path = str(Path(settings.model_path).resolve())
            artifact_sha256 = None
            if str(settings.model_path).endswith(".joblib"):
                sha256_path = Path(settings.model_path).with_name(
                    Path(settings.model_path).name + ".sha256"
                )
                if sha256_path.exists():
                    artifact_sha256 = sha256_path.read_text().strip()
            await db.register_model(active_model, artifact_path, artifact_sha256)

    @app.on_event("shutdown")
    async def shutdown() -> None:
        if active_llm_provider is not None:
            await active_llm_provider.close()
        await close_database()

    async def authenticate(x_api_key: str | None = Header(default=None)) -> None:
        # Fail closed: if no API key is configured, reject all protected requests.
        # This prevents accidental exposure when API_KEY is unset in production.
        if not settings.api_key:
            raise HTTPException(status_code=401, detail="API key not configured on server")
        if x_api_key is None or not hmac.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.middleware("http")
    async def limit_body(request: Request, call_next: Any) -> Response:
        started = time.perf_counter()
        path = request.url.path
        route = (
            path
            if path
            in {
                "/",
                "/health",
                "/ready",
                "/version",
                "/metrics",
                "/api/v1/predict",
                "/api/v1/batch-predict",
                "/predict",  # Form endpoint
            }
            else "unmatched"
        )
        status = 500
        try:
            if request.method == "POST" and (path.startswith("/api/") or path == "/predict"):
                content_type = request.headers.get("content-type", "").split(";")[0].lower()
                # For API routes, validate JSON content type before body parsing.
                if path.startswith("/api/") and content_type != "application/json":
                    status = 415
                    return JSONResponse(
                        {"detail": "Content-Type must be application/json"}, status_code=415
                    )
            response: Response = await call_next(request)
            status = response.status_code
            return response
        finally:
            REQUESTS.labels(route, str(status)).inc()
            logger.info(
                "request_complete path=%s status=%s duration_ms=%d",
                route,
                status,
                round((time.perf_counter() - started) * 1000),
            )

    # Security headers middleware - applied to all responses
    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        # Content-Security-Policy: templates contain no scripts and no inline
        # event handlers, so scripts are disabled outright. Inline styles are
        # retained because the self-contained templates use <style> blocks.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'none'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "font-src 'self'; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "form-action 'self'; "
            "base-uri 'self'"
        )
        # Prevent MIME type sniffing
        response.headers["X-Content-Type-Options"] = "nosniff"
        # Prevent clickjacking
        response.headers["X-Frame-Options"] = "DENY"
        # Referrer policy
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        # Permissions policy - restrict powerful features
        response.headers["Permissions-Policy"] = (
            "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
            "magnetometer=(), microphone=(), payment=(), usb=()"
        )
        return response

    async def infer(urls: list[str]) -> list[dict[str, Any]]:
        if active_model is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        if len(urls) > settings.max_batch_size:
            raise HTTPException(status_code=413, detail="Batch too large")
        try:
            await asyncio.wait_for(capacity.acquire(), timeout=settings.inference_timeout_seconds)
        except TimeoutError as exc:
            ERRORS.inc()
            raise HTTPException(status_code=503, detail="Inference capacity exhausted") from exc
        loop = asyncio.get_running_loop()
        started = time.perf_counter()
        try:
            future = loop.run_in_executor(
                executor, lambda: [active_model.predict(url) for url in urls]
            )
            future.add_done_callback(lambda _: capacity.release())
            predictions = await asyncio.wait_for(
                asyncio.shield(future), timeout=settings.inference_timeout_seconds
            )
            for item in predictions:
                PREDICTIONS.labels(item["prediction"]).inc()
            LATENCY.observe(time.perf_counter() - started)
            return predictions
        except TimeoutError as exc:
            ERRORS.inc()
            raise HTTPException(status_code=504, detail="Inference timeout") from exc
        except Exception:
            ERRORS.inc()
            logger.exception("inference_failed")
            raise HTTPException(status_code=500, detail="Inference failed") from None

    async def generate_explanation(url: str, prediction: dict[str, Any]) -> dict[str, Any] | None:
        """Generate an explanation without ever sending the URL to the provider."""
        if active_llm_provider is None or active_model is None:
            return None
        context = ExplanationContext(
            prediction=prediction["prediction"],
            model_score=prediction["model_score"],
            band=prediction["band"],
            model_version=active_model.version,
            features=extract_features_dict(url),
            registrable_domain=extract_registrable_domain(url),
        )
        async with llm_capacity:
            result = await active_llm_provider.explain(context)
        return {
            "status": result.status,
            "text": result.text,
            "provider": result.provider,
            "model": result.model,
            "error": result.error,
        }

    async def persist_prediction(
        url: str,
        prediction: dict[str, Any],
        latency_ms: int,
        client_ip: str | None,
        explanation: dict[str, Any] | None = None,
    ) -> None:
        if not db:
            return
        model_record = await db.get_active_model()
        if not model_record:
            return
        await db.log_prediction(
            model_id=model_record.id,
            url_redacted=redact_url(url),
            registrable_domain=extract_registrable_domain(url),
            prediction=prediction["prediction"],
            model_score=prediction["model_score"],
            band=prediction["band"],
            latency_ms=latency_ms,
            client_ip=client_ip,
            explanation_status=explanation.get("status") if explanation else None,
            explanation_text=explanation.get("text") if explanation else None,
            explanation_provider=explanation.get("provider") if explanation else None,
            explanation_model=explanation.get("model") if explanation else None,
            explanation_error=explanation.get("error") if explanation else None,
        )

    # --- CSRF Protection ---
    # Simple same-site CSRF protection using a per-session token stored in a cookie.
    # For a loopback-only service, this provides defense against cross-origin form submissions.
    def _generate_csrf_token() -> str:
        import secrets

        return secrets.token_urlsafe(32)

    def _get_csrf_token(request: Request) -> str:
        # Get token from cookie, or generate new one
        token = request.cookies.get("csrf_token")
        if not token:
            token = _generate_csrf_token()
        return token

    def _verify_csrf_token(request: Request, form_token: str | None) -> bool:
        cookie_token = request.cookies.get("csrf_token")
        if not cookie_token or not form_token:
            return False
        return hmac.compare_digest(cookie_token, form_token)

    def _set_csrf_cookie(response: Response, token: str) -> None:
        response.set_cookie(
            key="csrf_token",
            value=token,
            httponly=True,
            secure=False,  # localhost HTTP
            samesite="strict",
            max_age=3600,
            path="/",
        )

    # --- UI Routes ---
    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        model_info = None
        if active_model:
            model_info = {
                "version": active_model.version,
                "algorithm": (
                    "Random Forest" if isinstance(active_model, RFModel) else "Logistic Regression"
                ),
                "threshold": active_model.threshold,
                "low_band": active_model.low,
                "high_band": active_model.high,
            }
        csrf_token = _get_csrf_token(request)
        response = templates.TemplateResponse(
            request,
            "index.html",
            {
                "request": request,
                "model": model_info,
                "version": __version__,
                "csrf_token": csrf_token,
            },
        )
        _set_csrf_cookie(response, csrf_token)
        return response

    @app.post("/predict", response_class=HTMLResponse)
    async def predict_ui(
        request: Request,
        url: str = Form(...),
        csrf_token: str | None = Form(default=None),
    ) -> HTMLResponse:
        # Verify CSRF token. The field is optional at the framework level so a
        # missing token reaches this branch and returns 403, not FastAPI's 422.
        if not _verify_csrf_token(request, csrf_token):
            csrf_cookie = _get_csrf_token(request)
            error_context = {
                "request": request,
                "error": "Invalid CSRF token. Please refresh the page and try again.",
                "model": None,
                "version": __version__,
                "csrf_token": csrf_cookie,
            }
            response = templates.TemplateResponse(
                request, "index.html", error_context, status_code=403
            )
            _set_csrf_cookie(response, csrf_cookie)
            return response

        if active_model is None:
            csrf_token = _get_csrf_token(request)
            error_context = {
                "request": request,
                "error": "Model unavailable",
                "model": None,
                "version": __version__,
                "csrf_token": csrf_token,
            }
            response = templates.TemplateResponse(
                request, "index.html", error_context, status_code=503
            )
            _set_csrf_cookie(response, csrf_token)
            return response
        try:
            parse_url(url)
        except ValueError as e:
            csrf_token = _get_csrf_token(request)
            error_context = {
                "request": request,
                "error": str(e),
                "model": None,
                "version": __version__,
                "csrf_token": csrf_token,
            }
            response = templates.TemplateResponse(
                request, "index.html", error_context, status_code=400
            )
            _set_csrf_cookie(response, csrf_token)
            return response

        started = time.perf_counter()
        predictions = await infer([url])
        latency_ms = round((time.perf_counter() - started) * 1000)

        explanation = await generate_explanation(url, predictions[0])
        await persist_prediction(
            url,
            predictions[0],
            latency_ms,
            request.client.host if request.client else None,
            explanation,
        )

        result_context = {
            "request": request,
            "url": url,
            "result": predictions[0],
            "latency_ms": latency_ms,
            "version": __version__,
            "model_low": active_model.low,
            "model_high": active_model.high,
            "explanation": explanation,
        }
        return templates.TemplateResponse(request, "result.html", result_context)

    # History pagination bounds
    HISTORY_MIN_LIMIT = 1
    HISTORY_MAX_LIMIT = 100
    HISTORY_DEFAULT_LIMIT = 50

    @app.get("/history", response_class=HTMLResponse)
    async def history(request: Request, limit: int = HISTORY_DEFAULT_LIMIT) -> HTMLResponse:
        # Validate pagination bounds - return 400 for invalid values
        if limit < HISTORY_MIN_LIMIT or limit > HISTORY_MAX_LIMIT:
            raise HTTPException(
                status_code=400,
                detail=f"limit must be between {HISTORY_MIN_LIMIT} and {HISTORY_MAX_LIMIT}",
            )
        if not db:
            history_context = {
                "request": request,
                "predictions": [],
                "stats": {},
                "version": __version__,
            }
            return templates.TemplateResponse(request, "history.html", history_context)
        predictions = await db.get_recent_predictions(limit)
        stats = await db.get_prediction_stats()
        history_context = {
            "request": request,
            "predictions": predictions,  # type: ignore[dict-item]
            "stats": stats,
            "version": __version__,
        }
        return templates.TemplateResponse(request, "history.html", history_context)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard(request: Request) -> HTMLResponse:
        model_info = None
        if active_model:
            model_info = {
                "version": active_model.version,
                "algorithm": (
                    "Random Forest" if isinstance(active_model, RFModel) else "Logistic Regression"
                ),
                "threshold": active_model.threshold,
                "low_band": active_model.low,
                "high_band": active_model.high,
            }
        # Get recent predictions and stats for dashboard
        predictions = []
        stats = {}
        if db:
            predictions = await db.get_recent_predictions(10)
            stats = await db.get_prediction_stats()

        report, _, report_error = load_ui_reports()
        if report is not None:
            if model_info is None:
                report = None
                report_error = "No model is loaded, so saved metrics are not shown."
            elif report["version"] != model_info["version"]:
                report_error = (
                    f"The saved report is for v{report['version']}, but the loaded model is "
                    f"v{model_info['version']}. No mismatched metrics are shown."
                )
                report = None

        dashboard_context = {
            "request": request,
            "model": model_info,
            "predictions": predictions,
            "stats": stats,
            "version": __version__,
            "llm": _llm_status(active_llm_provider),
            "report": report,
            "report_error": report_error,
        }
        return templates.TemplateResponse(request, "dashboard.html", dashboard_context)

    @app.get("/performance", response_class=HTMLResponse)
    async def performance(request: Request) -> HTMLResponse:
        report, sanity, report_error = load_ui_reports()

        perf_context = {
            "request": request,
            "report": report,
            "sanity": sanity,
            "report_error": report_error,
            "version": __version__,
        }
        return templates.TemplateResponse(request, "performance.html", perf_context)

    @app.get("/about", response_class=HTMLResponse)
    async def about(request: Request) -> HTMLResponse:
        report, sanity, report_error = load_ui_reports()

        about_context = {
            "request": request,
            "report": report,
            "sanity": sanity,
            "report_error": report_error,
            "version": __version__,
            "llm": _llm_status(active_llm_provider),
        }
        return templates.TemplateResponse(request, "about.html", about_context)

    # --- API Routes ---
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        if active_model is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        return {"status": "ready"}

    @app.get("/version")
    def version() -> dict[str, str]:
        return {
            "application": __version__,
            "model": active_model.version if active_model else "unavailable",
        }

    @app.get("/metrics", dependencies=[Depends(authenticate)])
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post(
        "/api/v1/predict", response_model=PredictResponse, dependencies=[Depends(authenticate)]
    )
    async def predict(body: PredictRequest, request: Request) -> dict[str, Any]:
        started = time.perf_counter()
        predictions = await infer([body.url])
        latency_ms = round((time.perf_counter() - started) * 1000)

        # Log to database
        if db:
            model_record = await db.get_active_model()
            if model_record:
                url_redacted = redact_url(body.url)
                reg_domain = extract_registrable_domain(body.url)
                pred = predictions[0]
                await db.log_prediction(
                    model_id=model_record.id,
                    url_redacted=url_redacted,
                    registrable_domain=reg_domain,
                    prediction=pred["prediction"],
                    model_score=pred["model_score"],
                    band=pred["band"],
                    latency_ms=latency_ms,
                    client_ip=request.client.host if request.client else None,
                )

        return predictions[0]

    @app.post(
        "/api/v1/batch-predict", response_model=BatchResponse, dependencies=[Depends(authenticate)]
    )
    async def batch_predict(body: BatchRequest, request: Request) -> dict[str, Any]:
        started = time.perf_counter()
        predictions = await infer(body.urls)
        latency_ms = round((time.perf_counter() - started) * 1000)

        # Log to database
        if db:
            model_record = await db.get_active_model()
            if model_record:
                for url, pred in zip(body.urls, predictions, strict=False):
                    url_redacted = redact_url(url)
                    reg_domain = extract_registrable_domain(url)
                    per_url_latency = latency_ms // len(predictions) if predictions else 0
                    await db.log_prediction(
                        model_id=model_record.id,
                        url_redacted=url_redacted,
                        registrable_domain=reg_domain,
                        prediction=pred["prediction"],
                        model_score=pred["model_score"],
                        band=pred["band"],
                        latency_ms=per_url_latency,
                        client_ip=request.client.host if request.client else None,
                    )

        return {"predictions": predictions}

    # --- LLM Explanation Routes ---
    @app.post("/api/v1/explain", dependencies=[Depends(authenticate)])
    async def explain(body: PredictRequest, request: Request) -> dict[str, Any]:
        """Generate an AI explanation for a URL prediction."""
        if active_model is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        if active_llm_provider is None:
            raise HTTPException(status_code=503, detail="LLM provider not configured")

        started = time.perf_counter()
        predictions = await infer([body.url])
        latency_ms = round((time.perf_counter() - started) * 1000)
        prediction = predictions[0]
        explanation = await generate_explanation(body.url, prediction)
        await persist_prediction(
            body.url,
            prediction,
            latency_ms,
            request.client.host if request.client else None,
            explanation,
        )

        return {
            "prediction": prediction["prediction"],
            "model_score": prediction["model_score"],
            "band": prediction["band"],
            "model_version": active_model.version,
            "threshold": prediction["threshold"],
            "explanation": explanation,
        }

    return app
