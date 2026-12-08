"""Random Forest tree-count experiment, selected on validation data only.

The experiment asks whether a smaller prefix of the trained v5 forest keeps the
validation metrics within a pre-registered tolerance. It does not touch the test
partition. Any adopted model would be a new version; v5 remains available.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from phishing_url_detector.artifact import RFModel, load_any_model
from phishing_url_detector.data import prepare_dataset
from phishing_url_detector.evaluation import classification_metrics, select_binary_threshold
from phishing_url_detector.features import feature_matrix
from phishing_url_detector.splitting import SplitConfig, split_rows

TREE_COUNTS = (25, 50, 75, 100, 150, 200)
F1_TOLERANCE = 0.005
ROC_TOLERANCE = 0.003
BRIER_TOLERANCE = 0.005


def _metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    return classification_metrics(labels, scores, threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/combined_dataset_v5.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model_v5.joblib"))
    parser.add_argument("--report", type=Path, default=Path("docs/02-rf-size-experiment.md"))
    parser.add_argument("--json", type=Path, default=Path("docs/02-rf-size-experiment.json"))
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path("/tmp/opencode"),  # noqa: S108 - approved local scratch directory
    )
    args = parser.parse_args()

    prepared = prepare_dataset(
        args.dataset, maximum_rows=1_000_000, maximum_dataset_bytes=500_000_000
    )
    split = split_rows(prepared.rows, SplitConfig())
    rows = split.validation
    labels = np.asarray([row.label for row in rows], dtype=np.int64)
    matrix = feature_matrix([row.url for row in rows])

    model = load_any_model(args.model)
    if not isinstance(model, RFModel):
        raise SystemExit("This experiment expects the Random Forest artifact")
    estimator = model.estimator
    full_estimators = list(estimator.estimators_)
    full_count = len(full_estimators)
    counts = sorted({count for count in TREE_COUNTS if count <= full_count} | {full_count})
    full_threshold = model.threshold

    results: list[dict[str, Any]] = []
    for count in counts:
        estimator.estimators_ = full_estimators[:count]
        estimator.n_estimators = count
        started = time.perf_counter()
        scores = estimator.predict_proba(matrix)[:, 1]
        predict_seconds = time.perf_counter() - started
        threshold = select_binary_threshold(labels, scores)
        selected = _metrics(labels, scores, threshold)
        at_full = _metrics(labels, scores, full_threshold)
        artifact_path = args.scratch / f"rf_prefix_{count}.joblib"
        started = time.perf_counter()
        joblib.dump(estimator, artifact_path)
        save_seconds = time.perf_counter() - started
        artifact_bytes = artifact_path.stat().st_size
        artifact_path.unlink()
        result = {
            "trees": count,
            "artifact_bytes": artifact_bytes,
            "artifact_mib": round(artifact_bytes / (1024 * 1024), 1),
            "predict_seconds": round(predict_seconds, 3),
            "save_seconds": round(save_seconds, 3),
            "threshold": threshold,
            "f1": selected["f1"],
            "roc_auc": selected["roc_auc"],
            "brier": selected["brier"],
            "accuracy": selected["accuracy"],
            "precision": selected["precision"],
            "recall": selected["recall"],
            "false_positive_rate": selected["false_positive_rate"],
            "false_negative_rate": selected["false_negative_rate"],
            "f1_at_v5_threshold": at_full["f1"],
        }
        results.append(result)
        print(json.dumps(result), flush=True)

    estimator.estimators_ = full_estimators
    estimator.n_estimators = full_count

    full = next(item for item in results if item["trees"] == full_count)
    qualifying = [
        item
        for item in results
        if item["trees"] < full_count
        and item["f1"] >= full["f1"] - F1_TOLERANCE
        and item["roc_auc"] >= full["roc_auc"] - ROC_TOLERANCE
        and item["brier"] <= full["brier"] + BRIER_TOLERANCE
    ]
    smallest = min(qualifying, key=lambda item: item["trees"]) if qualifying else None
    decision = (
        f"Adopt {smallest['trees']} trees as a candidate v6 (validation-only choice)."
        if smallest
        else "No smaller prefix met the tolerance; keep the full forest."
    )

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(
            {
                "model": str(args.model),
                "model_version": model.version,
                "validation_rows": len(rows),
                "full_threshold": full_threshold,
                "tolerances": {
                    "f1": F1_TOLERANCE,
                    "roc_auc": ROC_TOLERANCE,
                    "brier": BRIER_TOLERANCE,
                },
                "results": results,
                "decision": decision,
                "adopted_trees": smallest["trees"] if smallest else None,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Random Forest tree-count experiment (v5)",
        "",
        "The v5 artifact is 647 MiB and takes a long time to checksum and load from",
        "the WSL `/mnt/c` mount. This experiment measures whether a prefix of the",
        "already-trained forest keeps validation quality while shrinking the artifact.",
        "",
        "Selection uses **validation data only**; the test partition is not read by this",
        "script. The pre-registered tolerances are: F1 within 0.005, ROC-AUC within",
        "0.003, and Brier within 0.005 of the full 200-tree forest. The smallest",
        "qualifying prefix would be adopted as v6; v5 remains selectable.",
        "",
        f"- Model: `{args.model}` (version `{model.version}`)",
        f"- Validation rows: {len(rows):,}",
        f"- v5 threshold: `{full_threshold}`",
        "",
        "| Trees | Artifact | Validation F1 | ROC-AUC | Brier | FPR | FNR | Predict (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        lines.append(
            f"| {item['trees']} | {item['artifact_mib']:.1f} MiB | {item['f1']:.4f} | "
            f"{item['roc_auc']:.4f} | {item['brier']:.4f} | "
            f"{item['false_positive_rate']:.4f} | {item['false_negative_rate']:.4f} | "
            f"{item['predict_seconds']:.2f} |"
        )
    lines += [
        "",
        "Each row selects its own threshold on validation; `F1 at v5 threshold` is",
        "reported in the JSON for comparison.",
        "",
        "## Decision",
        "",
        decision,
        "",
    ]
    if smallest:
        lines += [
            f"The {smallest['trees']}-tree prefix is {smallest['artifact_mib']:.1f} MiB, "
            f"a {full['artifact_mib'] / smallest['artifact_mib']:.1f}× reduction. Its",
            f"validation F1 is {smallest['f1']:.4f} versus {full['f1']:.4f} for the full",
            "forest. Because the choice was made on validation only, a v6 adoption still",
            "needs its own single test evaluation if the project decides to replace v5.",
            "",
        ]
    else:
        lines += [
            "The full 200-tree forest stays. Reducing the tree count did not preserve",
            "validation quality within the stated tolerance.",
            "",
        ]
    lines += [
        "## Startup implication",
        "",
        "The artifact size is only one part of startup. Checksum verification, joblib",
        "unpickling, and filesystem speed also matter; see",
        "`docs/02-startup-measurement.md` for the measured load paths.",
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(decision)
    print(f"wrote {args.report} and {args.json}")


if __name__ == "__main__":
    main()
