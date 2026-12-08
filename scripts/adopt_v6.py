"""Adopt the 50-tree prefix of v5 as v6.

The tree count was selected on validation only by
``scripts/rf_size_experiment.py``. This script performs the single confirmatory
test evaluation for v6, writes the compressed artifact and metadata, and leaves
v5 untouched so it remains selectable with ``MODEL_PATH``.

Disclosure: v5's test metrics were evaluated earlier in the project. v6 was
selected without reading test labels; its test evaluation is the final model's
confirmatory pass, not a tuning signal.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from phishing_url_detector.artifact import (
    RFModel,
    load_any_model,
    save_rf_model,
)
from phishing_url_detector.data import prepare_dataset
from phishing_url_detector.evaluation import (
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
from phishing_url_detector.training import TrainingConfig

VERSION = "6.0.0"
TREES = 50
SAMPLE_URLS = (
    "https://example.com/",
    "http://example.org/login",
    "https://www.google.com/",
    "https://github.com/psf/requests",
    "http://192.0.2.45/login.php",
    "https://xn--bcher-kva.example/",
    "https://example.com/path?q=1",
    "http://paypal-secure-login.example/verify-account",
    "https://cdn.example.org/app.js",
    "http://neverssl.com/",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/combined_dataset_v5.csv"))
    parser.add_argument("--source", type=Path, default=Path("models/model_v5.joblib"))
    parser.add_argument(
        "--source-metadata",
        type=Path,
        default=Path("models/model_v5.joblib.metadata.json"),
    )
    parser.add_argument("--output", type=Path, default=Path("models/model_v6.joblib"))
    parser.add_argument("--default", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--config", type=Path, default=Path("configs/training.json"))
    parser.add_argument("--summary", type=Path, default=Path("docs/02-model-v6-summary.json"))
    args = parser.parse_args()

    config = TrainingConfig.load(args.config)
    prepared = prepare_dataset(
        args.dataset,
        maximum_rows=config.maximum_rows,
        maximum_dataset_bytes=config.maximum_dataset_bytes,
    )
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

    model = load_any_model(args.source)
    if not isinstance(model, RFModel):
        raise SystemExit("Source artifact must be the Random Forest v5 model")
    estimator = model.estimator
    if len(estimator.estimators_) < TREES:
        raise SystemExit("Source forest has fewer trees than requested")
    estimator.estimators_ = estimator.estimators_[:TREES]
    estimator.n_estimators = TREES

    validation_labels = np.asarray([row.label for row in split.validation], dtype=np.int64)
    validation_scores = estimator.predict_proba(
        feature_matrix([row.url for row in split.validation])
    )[:, 1]
    threshold = select_binary_threshold(validation_labels, validation_scores)
    bands = select_bands(
        validation_labels,
        validation_scores,
        threshold,
        target_precision=config.target_precision,
        minimum_support=config.min_band_support,
    )
    validation_evaluation = evaluate(validation_labels, validation_scores, bands)

    test_labels = np.asarray([row.label for row in split.test], dtype=np.int64)
    test_scores = estimator.predict_proba(feature_matrix([row.url for row in split.test]))[:, 1]
    test_evaluation = evaluate(test_labels, test_scores, bands)

    payload = {
        "version": VERSION,
        "threshold": bands.binary,
        "bands": {"low": bands.low, "high": bands.high},
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "scikit_learn_version": sklearn.__version__,
    }
    digest = save_rf_model(args.output, estimator, payload, compress=3)
    output_bytes = args.output.stat().st_size

    source_metadata = json.loads(args.source_metadata.read_text(encoding="utf-8"))
    size_experiment = json.loads(
        Path("docs/02-rf-size-experiment.json").read_text(encoding="utf-8")
    )
    metadata: dict[str, Any] = {
        **source_metadata,
        "model_version": VERSION,
        "algorithm": "random_forest",
        "artifact": {
            "path": str(args.output),
            "sha256": digest,
            "format": "joblib-rf-v1",
            "bytes": output_bytes,
            "compression": "zlib-3",
            "source_sha256": source_metadata["artifact"]["sha256"],
        },
        "validation": {
            **validation_evaluation,
            "bands": bands.as_dict(),
        },
        "test": test_evaluation,
        "candidates": {
            **source_metadata.get("candidates", {}),
            "random_forest": {
                "threshold": bands.binary,
                "metrics": classification_metrics(
                    validation_labels, validation_scores, bands.binary
                ),
            },
        },
        "selection": {
            "selected": "random_forest",
            "reason": (
                f"{TREES}-tree prefix of v5 selected on validation only: "
                f"validation F1 {validation_evaluation['binary']['f1']:.6f}, "
                f"ROC-AUC {validation_evaluation['binary']['roc_auc']:.6f}. "
                "The full 200-tree forest remains selectable as v5."
            ),
            "size_experiment": {
                "tolerances": size_experiment["tolerances"],
                "results": size_experiment["results"],
                "adopted_trees": TREES,
                "source_model": "5.0.0",
                "test_disclosure": (
                    "v5 was evaluated on test earlier. v6 was selected without test labels; "
                    "this is v6's single confirmatory test evaluation."
                ),
            },
        },
        "ablation": {
            **source_metadata.get("ablation", {}),
            "note": (
                "Ablation was run on the 200-tree v5 forest and was not rerun "
                "for the 50-tree prefix."
            ),
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "trained_at": datetime.now(UTC).isoformat(),
        "config": {**source_metadata.get("config", {}), "rf_n_estimators": TREES},
    }
    metadata_path = args.output.with_name(args.output.name + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    # Make v6 the default artifact without deleting v5.
    shutil.copyfile(args.output, args.default)
    shutil.copyfile(
        args.output.with_name(args.output.name + ".sha256"),
        args.default.with_name(args.default.name + ".sha256"),
    )
    default_metadata = {**metadata, "artifact": {**metadata["artifact"], "path": str(args.default)}}
    args.default.with_name(args.default.name + ".metadata.json").write_text(
        json.dumps(default_metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    loaded = load_any_model(args.default)
    if not isinstance(loaded, RFModel):
        raise SystemExit("Default artifact did not load as a Random Forest")
    before = estimator.predict_proba(feature_matrix(list(SAMPLE_URLS)))[:, 1]
    after = loaded.estimator.predict_proba(feature_matrix(list(SAMPLE_URLS)))[:, 1]
    max_difference = float(np.max(np.abs(before - after)))
    if not np.allclose(before, after, rtol=0.0, atol=1e-12):
        raise SystemExit(
            f"Default artifact predictions differ from the selected forest: {max_difference}"
        )

    summary = {
        "version": VERSION,
        "trees": TREES,
        "artifact": str(args.output),
        "artifact_bytes": output_bytes,
        "artifact_mib": round(output_bytes / (1024 * 1024), 2),
        "source_artifact_bytes": args.source.stat().st_size,
        "default_artifact": str(args.default),
        "threshold": bands.binary,
        "bands": bands.as_dict(),
        "validation": validation_evaluation["binary"],
        "test": test_evaluation["binary"],
        "validation_bands": validation_evaluation["bands"],
        "test_bands": test_evaluation["bands"],
        "sample_predictions_identical": True,
        "max_abs_prediction_difference": max_difference,
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
