"""Reproducible training: cleaning, grouped splits, candidates, and ablation."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from phishing_url_detector.artifact import save_model, save_rf_model, sha256_file
from phishing_url_detector.data import prepare_dataset
from phishing_url_detector.evaluation import (
    BandThresholds,
    classification_metrics,
    evaluate,
    select_bands,
    select_binary_threshold,
)
from phishing_url_detector.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    feature_matrix,
)
from phishing_url_detector.splitting import SplitConfig, split_rows

ABLATION_FEATURES = ("uses_https", "url_length", "path_length", "starts_with_www")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    n_folds: int = 20
    train_folds: int = 14
    validation_folds: int = 3
    test_folds: int = 3
    regularization_c: float = 1.0
    max_iterations: int = 1000
    rf_n_estimators: int = 200
    rf_max_depth: int | None = None
    rf_min_samples_leaf: int = 1
    rf_n_jobs: int = -1
    maximum_rows: int = 500_000
    maximum_dataset_bytes: int = 134_217_728
    special_group: str = "weeblysite.com"
    lr_tolerance: float = 0.01
    roc_tolerance: float = 0.005
    target_precision: float = 0.90
    min_band_support: int = 20

    @classmethod
    def load(cls, path: Path) -> TrainingConfig:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or set(document) != set(cls.__dataclass_fields__):
            raise ValueError("Training config keys do not match the expected schema")
        config = cls(**document)
        config.validate()
        return config

    def validate(self) -> None:
        if self.regularization_c <= 0 or self.max_iterations < 100:
            raise ValueError("Invalid Logistic Regression hyperparameters")
        if self.rf_n_estimators < 10 or self.rf_min_samples_leaf < 1:
            raise ValueError("Invalid Random Forest hyperparameters")
        if self.lr_tolerance < 0 or self.roc_tolerance < 0:
            raise ValueError("Tolerances must be non-negative")
        if not 0 < self.target_precision <= 1:
            raise ValueError("target_precision must be in (0, 1]")
        if self.min_band_support < 1:
            raise ValueError("min_band_support must be positive")


def _matrix(rows: list[Any], names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    matrix = feature_matrix([row.url for row in rows])
    indices = [FEATURE_NAMES.index(name) for name in names]
    return matrix[:, indices]


def _labels(rows: list[Any]) -> np.ndarray:
    return np.asarray([row.label for row in rows], dtype=np.int64)


def _fit_logistic(
    matrix: np.ndarray, labels: np.ndarray, config: TrainingConfig
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(matrix)
    estimator = LogisticRegression(
        C=config.regularization_c,
        max_iter=config.max_iterations,
        class_weight="balanced",
        random_state=config.seed,
    )
    estimator.fit(scaler.transform(matrix), labels)
    return scaler, estimator


def _fit_random_forest(
    matrix: np.ndarray, labels: np.ndarray, config: TrainingConfig
) -> RandomForestClassifier:
    estimator = RandomForestClassifier(
        n_estimators=config.rf_n_estimators,
        max_depth=config.rf_max_depth,
        min_samples_leaf=config.rf_min_samples_leaf,
        class_weight="balanced",
        random_state=config.seed,
        n_jobs=config.rf_n_jobs,
    )
    estimator.fit(matrix, labels)
    return estimator


def _logistic_scores(
    scaler: StandardScaler, estimator: LogisticRegression, matrix: np.ndarray
) -> np.ndarray:
    return np.asarray(estimator.predict_proba(scaler.transform(matrix))[:, 1], dtype=np.float64)


def _forest_scores(estimator: Any, matrix: np.ndarray) -> np.ndarray:
    return np.asarray(estimator.predict_proba(matrix)[:, 1], dtype=np.float64)


def _candidate(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    threshold = select_binary_threshold(labels, scores)
    return {
        "threshold": round(float(threshold), 6),
        "metrics": classification_metrics(labels, scores, threshold),
    }


def _select_candidate(
    logistic: dict[str, Any],
    forest: dict[str, Any],
    config: TrainingConfig,
) -> tuple[str, str]:
    logistic_f1 = float(logistic["metrics"]["f1"])
    forest_f1 = float(forest["metrics"]["f1"])
    logistic_auc = float(logistic["metrics"]["roc_auc"] or 0.0)
    forest_auc = float(forest["metrics"]["roc_auc"] or 0.0)
    f1_gap = forest_f1 - logistic_f1
    auc_gap = forest_auc - logistic_auc
    if f1_gap <= config.lr_tolerance and auc_gap <= config.roc_tolerance:
        return (
            "logistic_regression",
            f"Random Forest validation F1 advantage {f1_gap:+.4f} <= "
            f"{config.lr_tolerance} and ROC-AUC advantage {auc_gap:+.4f} <= "
            f"{config.roc_tolerance}; keep the inspectable JSON artifact.",
        )
    return (
        "random_forest",
        f"Random Forest validation F1 advantage {f1_gap:+.4f} exceeds "
        f"{config.lr_tolerance} or ROC-AUC advantage {auc_gap:+.4f} exceeds "
        f"{config.roc_tolerance}.",
    )


def _save_artifact(
    artifact_path: Path,
    selected: str,
    version: str,
    bands: BandThresholds,
    scaler: StandardScaler | None,
    logistic: LogisticRegression | None,
    forest: Any | None,
) -> tuple[Path, str, str]:
    if selected == "logistic_regression":
        artifact_path = artifact_path.with_suffix(".json")
        if scaler is None or logistic is None:
            raise ValueError("Logistic Regression artifact requires a fitted model")
        payload = {
            "features": list(FEATURE_NAMES),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "means": scaler.mean_.tolist(),
            "scales": scaler.scale_.tolist(),
            "coefficients": logistic.coef_[0].tolist(),
            "intercept": float(logistic.intercept_[0]),
            "threshold": bands.binary,
            "bands": {"low": bands.low, "high": bands.high},
            "version": version,
        }
        save_model(artifact_path, payload)
        return artifact_path, sha256_file(artifact_path), "json-logreg-v2"

    artifact_path = artifact_path.with_suffix(".joblib")
    if forest is None:
        raise ValueError("Random Forest artifact requires a fitted model")
    payload = {
        "version": version,
        "threshold": bands.binary,
        "bands": {"low": bands.low, "high": bands.high},
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "scikit_learn_version": sklearn.__version__,
    }
    digest = save_rf_model(artifact_path, forest, payload)
    return artifact_path, digest, "joblib-rf-v1"


def train(
    dataset_path: Path,
    artifact_path: Path,
    config_path: Path,
    version: str = "1.0.0",
    quarantine_path: Path = Path("data/processed/quarantine.json"),
) -> dict[str, Any]:
    config = TrainingConfig.load(config_path)
    prepared = prepare_dataset(
        dataset_path,
        maximum_rows=config.maximum_rows,
        maximum_dataset_bytes=config.maximum_dataset_bytes,
    )
    prepared.write_quarantine(quarantine_path)

    split = split_rows(
        prepared.rows,
        SplitConfig(
            seed=config.seed,
            n_folds=config.n_folds,
            train_folds=config.train_folds,
            validation_folds=config.validation_folds,
            test_folds=config.test_folds,
            special_group=config.special_group,
        ),
    )

    train_full = _matrix(split.train)
    validation_full = _matrix(split.validation)
    test_full = _matrix(split.test)
    train_labels = _labels(split.train)
    validation_labels = _labels(split.validation)
    test_labels = _labels(split.test)

    lr_scaler, lr_model = _fit_logistic(train_full, train_labels, config)
    lr_validation = _logistic_scores(lr_scaler, lr_model, validation_full)
    lr_candidate = _candidate(validation_labels, lr_validation)

    rf_model = _fit_random_forest(train_full, train_labels, config)
    rf_validation = _forest_scores(rf_model, validation_full)
    rf_candidate = _candidate(validation_labels, rf_validation)

    selected, reason = _select_candidate(lr_candidate, rf_candidate, config)
    selected_scores = lr_validation if selected == "logistic_regression" else rf_validation
    selected_candidate = lr_candidate if selected == "logistic_regression" else rf_candidate
    bands = select_bands(
        validation_labels,
        selected_scores,
        selected_candidate["threshold"],
        target_precision=config.target_precision,
        minimum_support=config.min_band_support,
    )
    validation_evaluation = evaluate(validation_labels, selected_scores, bands)

    test_scores = (
        _logistic_scores(lr_scaler, lr_model, test_full)
        if selected == "logistic_regression"
        else _forest_scores(rf_model, test_full)
    )
    test_evaluation = evaluate(test_labels, test_scores, bands)

    ablation_names = tuple(name for name in FEATURE_NAMES if name not in ABLATION_FEATURES)
    train_ablation = _matrix(split.train, ablation_names)
    validation_ablation = _matrix(split.validation, ablation_names)
    lr_ablation_scaler, lr_ablation_model = _fit_logistic(train_ablation, train_labels, config)
    lr_ablation = _candidate(
        validation_labels,
        _logistic_scores(lr_ablation_scaler, lr_ablation_model, validation_ablation),
    )
    rf_ablation_model = _fit_random_forest(train_ablation, train_labels, config)
    rf_ablation = _candidate(
        validation_labels,
        _forest_scores(rf_ablation_model, validation_ablation),
    )

    artifact_path, artifact_digest, artifact_format = _save_artifact(
        artifact_path,
        selected,
        version,
        bands,
        lr_scaler if selected == "logistic_regression" else None,
        lr_model if selected == "logistic_regression" else None,
        rf_model if selected == "random_forest" else None,
    )

    metadata: dict[str, Any] = {
        "model_version": version,
        "algorithm": selected,
        "artifact": {
            "path": str(artifact_path),
            "sha256": artifact_digest,
            "format": artifact_format,
        },
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "dataset": {
            "sha256": prepared.dataset_sha256,
            "total_rows": prepared.total_rows,
            "valid_rows": prepared.valid_rows,
            "unique_urls": prepared.unique_urls,
            "usable_rows": len(prepared.rows),
            "source_label_counts": prepared.source_label_counts,
            "label_counts": prepared.label_counts,
            "group_count": prepared.group_count,
            "largest_groups": prepared.largest_groups,
            "quarantine": prepared.quarantine_summary(),
        },
        "split": {
            **split.summary(),
            "seed": config.seed,
            "n_folds": config.n_folds,
            "special_group": config.special_group,
        },
        "validation": {
            **validation_evaluation,
            "bands": bands.as_dict(),
        },
        "test": test_evaluation,
        "candidates": {
            "logistic_regression": lr_candidate,
            "random_forest": rf_candidate,
        },
        "ablation": {
            "dropped_features": list(ABLATION_FEATURES),
            "logistic_regression": lr_ablation,
            "random_forest": rf_ablation,
        },
        "selection": {
            "selected": selected,
            "reason": reason,
            "lr_tolerance": config.lr_tolerance,
            "roc_tolerance": config.roc_tolerance,
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "trained_at": datetime.now(UTC).isoformat(),
        "config": asdict(config),
    }
    metadata_path = artifact_path.with_name(artifact_path.name + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata
