import numpy as np

from phishing_url_detector.evaluation import (
    BandThresholds,
    band_metrics,
    classification_metrics,
    evaluate,
    reliability_table,
    select_bands,
    select_binary_threshold,
)


def test_known_confusion_matrix_and_rates() -> None:
    result = classification_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.9, 0.2, 0.8]),
        0.5,
    )

    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert result["false_positive_rate"] == 0.5
    assert result["false_negative_rate"] == 0.5
    assert result["brier"] == 0.375


def test_threshold_selection_separates_clear_cases() -> None:
    threshold = select_binary_threshold(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.2, 0.8, 0.9]),
    )

    assert 0.2 < threshold <= 0.8


def test_bands_are_ordered_and_contain_binary_threshold() -> None:
    bands = select_bands(
        np.asarray([0, 0, 0, 1, 1, 1]),
        np.asarray([0.05, 0.1, 0.4, 0.6, 0.9, 0.95]),
        binary_threshold=0.5,
        target_precision=0.9,
        minimum_support=1,
    )

    assert 0 < bands.low < bands.high < 1
    assert bands.low <= bands.binary <= bands.high


def test_band_metrics_cover_all_rows() -> None:
    bands = BandThresholds(binary=0.5, low=0.3, high=0.7, method="test")
    result = band_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
        bands,
    )

    assert sum(item["count"] for item in result.values()) == 4
    assert result["likely_legitimate"]["observed_phishing_rate"] == 0.0
    assert result["likely_phishing"]["observed_phishing_rate"] == 1.0


def test_reliability_table_is_non_empty() -> None:
    table = reliability_table(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
    )

    assert sum(item["count"] for item in table) == 4
    assert all(0 <= item["observed_phishing_rate"] <= 1 for item in table)


def test_evaluate_returns_all_sections() -> None:
    bands = BandThresholds(binary=0.5, low=0.3, high=0.7, method="test")
    result = evaluate(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
        bands,
    )

    assert set(result) == {"binary", "bands", "reliability"}
    assert result["binary"]["roc_auc"] == 1.0
