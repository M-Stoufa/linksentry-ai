"""Metrics, threshold selection, and display bands.

All threshold and band choices are made on validation data only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class BandThresholds:
    binary: float
    low: float
    high: float
    method: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "binary": round(self.binary, 6),
            "low": round(self.low, 6),
            "high": round(self.high, 6),
            "method": self.method,
        }


def select_binary_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.linspace(0.05, 0.95, 91)
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        current = float(f1_score(y_true, scores >= threshold, zero_division=0))
        if current > best_f1 or (
            current == best_f1 and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_f1 = current
            best_threshold = float(threshold)
    return best_threshold


def select_bands(
    y_true: np.ndarray,
    scores: np.ndarray,
    binary_threshold: float,
    target_precision: float = 0.90,
    minimum_support: int = 20,
) -> BandThresholds:
    candidates = np.linspace(0.01, 0.99, 99)

    high_candidates = []
    for threshold in candidates:
        predicted = scores >= threshold
        support = int(predicted.sum())
        if support < minimum_support:
            continue
        precision = float(precision_score(y_true, predicted, zero_division=0))
        if precision >= target_precision:
            high_candidates.append(float(threshold))

    low_candidates = []
    for threshold in candidates:
        predicted_legitimate = scores < threshold
        support = int(predicted_legitimate.sum())
        if support < minimum_support:
            continue
        true_legitimate = int(((y_true == 0) & predicted_legitimate).sum())
        false_legitimate = int(((y_true == 1) & predicted_legitimate).sum())
        denominator = true_legitimate + false_legitimate
        precision = true_legitimate / denominator if denominator else 0.0
        if precision >= target_precision:
            low_candidates.append(float(threshold))

    method = f"validation_precision_{target_precision:.2f}"
    if high_candidates:
        high = min(high_candidates)
    else:
        high = min(0.99, binary_threshold * 1.3)
        method = "fallback_around_binary"
    if low_candidates:
        low = max(low_candidates)
    else:
        low = max(0.01, binary_threshold * 0.7)
        method = "fallback_around_binary"

    low = min(low, binary_threshold)
    high = max(high, binary_threshold)
    if low >= high:
        low = max(0.01, binary_threshold - 0.01)
        high = min(0.99, binary_threshold + 0.01)
        method = "fallback_around_binary"
    return BandThresholds(binary=float(binary_threshold), low=low, high=high, method=method)


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predicted = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = (
        int(value) for value in confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    )
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    metrics: dict[str, Any] = {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true, predicted)), 6),
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 6),
        "brier": round(float(brier_score_loss(y_true, scores)), 6),
        "false_positive_rate": round(fp / (fp + tn), 6) if (fp + tn) else 0.0,
        "false_negative_rate": round(fn / (fn + tp), 6) if (fn + tp) else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": {"legitimate": negatives, "phishing": positives},
        "predicted_counts": {
            "legitimate": tn + fn,
            "phishing": fp + tp,
        },
    }
    if positives and negatives:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 6)
        metrics["pr_auc"] = round(float(average_precision_score(y_true, scores)), 6)
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def reliability_table(
    y_true: np.ndarray,
    scores: np.ndarray,
    bins: int = 10,
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    table = []
    for index in range(bins):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        if index == bins - 1:
            mask = (scores >= lower) & (scores <= upper)
        else:
            mask = (scores >= lower) & (scores < upper)
        count = int(mask.sum())
        if not count:
            continue
        table.append(
            {
                "lower": round(lower, 2),
                "upper": round(upper, 2),
                "count": count,
                "mean_score": round(float(scores[mask].mean()), 6),
                "observed_phishing_rate": round(float(y_true[mask].mean()), 6),
            }
        )
    return table


def band_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    bands: BandThresholds,
) -> dict[str, dict[str, Any]]:
    definitions = {
        "likely_legitimate": scores < bands.low,
        "suspicious": (scores >= bands.low) & (scores < bands.high),
        "likely_phishing": scores >= bands.high,
    }
    result = {}
    for name, mask in definitions.items():
        count = int(mask.sum())
        result[name] = {
            "count": count,
            "share": round(count / len(scores), 6) if len(scores) else 0.0,
            "mean_score": round(float(scores[mask].mean()), 6) if count else None,
            "observed_phishing_rate": round(float(y_true[mask].mean()), 6) if count else None,
        }
    return result


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    bands: BandThresholds,
) -> dict[str, Any]:
    return {
        "binary": classification_metrics(y_true, scores, bands.binary),
        "bands": band_metrics(y_true, scores, bands),
        "reliability": reliability_table(y_true, scores),
    }
