"""Read-only loaders for the saved evaluation reports shown in the UI.

The performance and dashboard pages must never contain hardcoded metrics.
All numbers come from JSON reports written by the project's own evaluation
scripts. Report paths are resolved from the project root, not from the
process working directory, so the application behaves the same when started
from another directory.

If a report is missing, unreadable, or structurally invalid, the loaders raise
``ReportUnavailable``. Callers render an explicit fallback instead of showing
stale or invented values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "docs"

MODEL_SUMMARY_FILENAME = "02-model-v6-summary.json"
SANITY_SUMMARY_FILENAME = "02-sanity-set.json"

METRIC_KEYS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier",
    "false_positive_rate",
    "false_negative_rate",
    "threshold",
)


class ReportUnavailable(RuntimeError):
    """Raised when a saved report cannot be used."""


def _load_json(filename: str) -> dict[str, Any]:
    path = REPORTS_DIR / filename
    if not path.is_file():
        raise ReportUnavailable(f"{filename} is missing")
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportUnavailable(f"{filename} could not be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReportUnavailable(f"{filename} must contain a JSON object")
    return cast(dict[str, Any], payload)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReportUnavailable(f"{label} is missing or malformed")
    return cast(dict[str, Any], value)


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportUnavailable(f"{label} must be numeric")
    return float(value)


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReportUnavailable(f"{label} must be an integer")
    return int(value)


def _validate_metrics(value: Any, label: str) -> dict[str, Any]:
    metrics = _mapping(value, label)
    for key in METRIC_KEYS:
        _number(metrics.get(key), f"{label}.{key}")

    support = _mapping(metrics.get("support"), f"{label}.support")
    for name in ("legitimate", "phishing"):
        _integer(support.get(name), f"{label}.support.{name}")

    matrix = metrics.get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != 2:
        raise ReportUnavailable(f"{label}.confusion_matrix must have two rows")
    for index, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != 2:
            raise ReportUnavailable(f"{label}.confusion_matrix row {index} must have two cells")
        for column, cell in enumerate(row):
            _integer(cell, f"{label}.confusion_matrix[{index}][{column}]")

    predicted = _mapping(metrics.get("predicted_counts"), f"{label}.predicted_counts")
    for name in ("legitimate", "phishing"):
        _integer(predicted.get(name), f"{label}.predicted_counts.{name}")
    return metrics


def _validate_bands(value: Any) -> dict[str, Any]:
    bands = _mapping(value, "bands")
    for key in ("binary", "low", "high"):
        _number(bands.get(key), f"bands.{key}")
    if not bands["low"] <= bands["binary"] <= bands["high"]:
        raise ReportUnavailable("bands must satisfy low <= binary <= high")
    return bands


def _validate_band_stats(value: Any, label: str) -> dict[str, Any]:
    stats = _mapping(value, label)
    _integer(stats.get("count"), f"{label}.count")
    for key in ("share", "mean_score", "observed_phishing_rate"):
        _number(stats.get(key), f"{label}.{key}")
    return stats


def load_model_performance() -> dict[str, Any]:
    """Load and validate the v6 model summary report."""
    summary = _load_json(MODEL_SUMMARY_FILENAME)

    validation = _validate_metrics(summary.get("validation"), "validation")
    test = _validate_metrics(summary.get("test"), "test")
    bands = _validate_bands(summary.get("bands"))

    test_bands_raw = _mapping(summary.get("test_bands"), "test_bands")
    test_bands: dict[str, Any] = {}
    for name in ("likely_legitimate", "suspicious", "likely_phishing"):
        test_bands[name] = _validate_band_stats(test_bands_raw.get(name), f"test_bands.{name}")

    return {
        "version": str(summary.get("version", "")),
        "trees": _integer(summary.get("trees"), "trees"),
        "artifact": str(summary.get("artifact", "")),
        "artifact_bytes": _integer(summary.get("artifact_bytes"), "artifact_bytes"),
        "artifact_mib": _number(summary.get("artifact_mib"), "artifact_mib"),
        "bands": bands,
        "validation": validation,
        "test": test,
        "test_bands": test_bands,
    }


def load_sanity_performance() -> dict[str, Any]:
    """Load and validate the independent sanity-set summary report."""
    summary = _load_json(SANITY_SUMMARY_FILENAME)

    for key in (
        "rows",
        "correct",
        "accuracy",
        "ci_low",
        "ci_high",
        "constant_legitimate",
        "constant_phishing",
        "balanced_accuracy",
        "misclassifications",
    ):
        if key in {"rows", "correct", "misclassifications"}:
            _integer(summary.get(key), key)
        else:
            _number(summary.get(key), key)

    for group_name in ("by_origin", "by_actual"):
        group = _mapping(summary.get(group_name), group_name)
        expected = (
            ("original", "expanded") if group_name == "by_origin" else ("legitimate", "phishing")
        )
        for name in expected:
            stats = _mapping(group.get(name), f"{group_name}.{name}")
            for key in ("rows", "correct"):
                _integer(stats.get(key), f"{group_name}.{name}.{key}")
            for key in ("accuracy", "ci_low", "ci_high"):
                _number(stats.get(key), f"{group_name}.{name}.{key}")

    return summary


def load_ui_reports() -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Load the reports shared by the dashboard, performance, and about pages.

    Returns ``(model_report, sanity_report, error)``. Either report may be
    ``None``; ``error`` is a human-readable summary of the failures, or
    ``None`` when both reports loaded.
    """
    model_report: dict[str, Any] | None = None
    sanity_report: dict[str, Any] | None = None
    errors: list[str] = []

    try:
        model_report = load_model_performance()
    except ReportUnavailable as exc:
        errors.append(str(exc))

    try:
        sanity_report = load_sanity_performance()
    except ReportUnavailable as exc:
        errors.append(str(exc))

    return model_report, sanity_report, "; ".join(errors) if errors else None
