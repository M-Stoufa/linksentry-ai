"""Model artifacts.

Logistic Regression uses a strict JSON artifact. Random Forest uses a joblib
artifact with a SHA-256 sidecar and pinned scikit-learn version. Neither loader
accepts arbitrary pickles.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

from phishing_url_detector.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_features,
)

ARTIFACT_FORMAT = "phishing-url-logreg-v2"
RF_FORMAT = "phishing-url-rf-v1"
MAX_ARTIFACT_BYTES = 65536


def _band(score: float, low: float, high: float) -> str:
    if score < low:
        return "likely_legitimate"
    if score < high:
        return "suspicious"
    return "likely_phishing"


def _prediction_payload(
    probability: float,
    threshold: float,
    low: float,
    high: float,
    version: str,
    contributions: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "prediction": "phishing" if probability >= threshold else "legitimate",
        "model_score": round(probability, 6),
        "band": _band(probability, low, high),
        "model_version": version,
        "threshold": threshold,
        "top_contributing_features": contributions,
    }


@dataclass(frozen=True)
class Model:
    version: str
    threshold: float
    low: float
    high: float
    means: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    intercept: float

    def predict(self, url: str) -> dict[str, Any]:
        features = extract_features(url)
        scaled = (features - self.means) / self.scales
        logit = float(np.dot(scaled, self.coefficients) + self.intercept)
        probability = 1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, logit))))
        contributions = scaled * self.coefficients
        ranked = np.argsort(np.abs(contributions))[::-1][:5]
        top = [
            {
                "feature": FEATURE_NAMES[index],
                "contribution": round(float(contributions[index]), 5),
            }
            for index in ranked
        ]
        return _prediction_payload(
            probability, self.threshold, self.low, self.high, self.version, top
        )


@dataclass(frozen=True)
class RFModel:
    version: str
    threshold: float
    low: float
    high: float
    estimator: Any
    feature_names: tuple[str, ...]

    def predict(self, url: str) -> dict[str, Any]:
        features = extract_features(url).reshape(1, -1)
        probability = float(self.estimator.predict_proba(features)[0, 1])
        return _prediction_payload(
            probability, self.threshold, self.low, self.high, self.version, []
        )


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Model artifact contains an invalid number")
    return float(value)


def _bands(payload: dict[str, Any]) -> tuple[float, float]:
    bands = payload["bands"]
    if not isinstance(bands, dict):
        raise ValueError("Model artifact bands must be an object")
    low = _number(bands["low"])
    high = _number(bands["high"])
    if not 0 <= low < high <= 1:
        raise ValueError("Model artifact bands must satisfy 0 <= low < high <= 1")
    return low, high


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path: Path) -> Model:
    if not path.is_file() or path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Model artifact is missing or oversized")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("format") != ARTIFACT_FORMAT:
            raise ValueError("Unsupported model artifact format")
        payload = document["model"]
        if not isinstance(payload, dict) or payload["features"] != list(FEATURE_NAMES):
            raise ValueError("Model feature schema mismatch")
        if payload.get("feature_schema_version") not in {None, FEATURE_SCHEMA_VERSION}:
            raise ValueError("Model feature schema version mismatch")
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if digest != document["sha256"]:
            raise ValueError("Model artifact checksum mismatch")
        means = np.asarray([_number(x) for x in payload["means"]], dtype=np.float64)
        scales = np.asarray([_number(x) for x in payload["scales"]], dtype=np.float64)
        coefficients = np.asarray([_number(x) for x in payload["coefficients"]], dtype=np.float64)
        if any(len(vector) != len(FEATURE_NAMES) for vector in (means, scales, coefficients)):
            raise ValueError("Model coefficient length mismatch")
        if np.any(scales <= 0):
            raise ValueError("Model scales must be positive")
        threshold = _number(payload["threshold"])
        if not 0 < threshold < 1:
            raise ValueError("Invalid model threshold")
        low, high = _bands(payload)
        version = payload["version"]
        if not isinstance(version, str) or not version or len(version) > 64:
            raise ValueError("Invalid model version")
        return Model(
            version=version,
            threshold=threshold,
            low=low,
            high=high,
            means=means,
            scales=scales,
            coefficients=coefficients,
            intercept=_number(payload["intercept"]),
        )
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Invalid model artifact") from exc


def save_model(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    document = {"format": ARTIFACT_FORMAT, "sha256": digest, "model": payload}
    candidate = path.with_suffix(path.suffix + ".tmp")
    candidate.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    candidate.replace(path)


def save_rf_model(
    path: Path,
    estimator: Any,
    payload: dict[str, Any],
    compress: int = 0,
) -> str:
    """Write a checksummed Random Forest artifact.

    ``compress`` is passed to joblib (0 disables compression). A compressed
    artifact is smaller and, on the measured WSL/ext4 paths, faster to load than
    an uncompressed file, at the cost of decompression CPU. The loader does not
    need to know which option was used: joblib records it in the file header.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"format": RF_FORMAT, "metadata": payload, "model": estimator}
    candidate = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(document, candidate, compress=compress)
    candidate.replace(path)
    digest = sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    sidecar.write_text(digest + "\n", encoding="ascii")
    return digest


def load_rf_model(path: Path) -> RFModel:
    if not path.is_file():
        raise ValueError("Random Forest artifact is missing")
    sidecar = path.with_name(path.name + ".sha256")
    if not sidecar.is_file():
        raise ValueError("Random Forest artifact checksum file is missing")
    expected = sidecar.read_text(encoding="ascii").strip()
    actual = sha256_file(path)
    if not hmac.compare_digest(expected, actual):
        raise ValueError("Random Forest artifact checksum mismatch")
    try:
        # joblib detects zlib compression from the file header. mmap_mode is
        # deliberately not used: cold random access on the WSL mount measured
        # slower than a sequential load, and it cannot be combined with
        # compression.
        document = joblib.load(path)
    except Exception as exc:
        raise ValueError("Random Forest artifact cannot be loaded") from exc
    if not isinstance(document, dict) or document.get("format") != RF_FORMAT:
        raise ValueError("Unsupported Random Forest artifact format")
    payload = document["metadata"]
    if not isinstance(payload, dict):
        raise ValueError("Invalid Random Forest metadata")
    if payload.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Random Forest feature schema mismatch")
    if payload.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("Random Forest feature schema version mismatch")
    if payload.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Random Forest scikit-learn version mismatch")
    threshold = _number(payload["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid Random Forest threshold")
    low, high = _bands(payload)
    version = payload["version"]
    if not isinstance(version, str) or not version or len(version) > 64:
        raise ValueError("Invalid Random Forest version")
    estimator = document["model"]
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ValueError("Random Forest estimator cannot score")
    return RFModel(
        version=version,
        threshold=threshold,
        low=low,
        high=high,
        estimator=estimator,
        feature_names=tuple(FEATURE_NAMES),
    )


def load_any_model(path: Path) -> Model | RFModel:
    if path.suffix == ".json":
        return load_model(path)
    if path.suffix in {".joblib", ".pkl"}:
        return load_rf_model(path)
    raise ValueError("Unsupported model artifact extension")
