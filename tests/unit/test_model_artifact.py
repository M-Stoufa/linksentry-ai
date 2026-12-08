import json
from pathlib import Path

import numpy as np
import pytest
import sklearn
from sklearn.ensemble import RandomForestClassifier

from phishing_url_detector.artifact import (
    load_model,
    load_rf_model,
    save_model,
    save_rf_model,
)
from phishing_url_detector.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def logreg_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "features": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "means": [0.0] * len(FEATURE_NAMES),
        "scales": [1.0] * len(FEATURE_NAMES),
        "coefficients": [0.0] * len(FEATURE_NAMES),
        "intercept": 0.0,
        "threshold": 0.5,
        "bands": {"low": 0.4, "high": 0.7},
        "version": "test-1",
    }
    payload.update(overrides)
    return payload


def test_logreg_round_trip_returns_score_and_band(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    save_model(path, logreg_payload())
    model = load_model(path)
    result = model.predict("https://example.org/")

    assert result["prediction"] == "phishing"
    assert result["model_score"] == 0.5
    assert result["band"] == "suspicious"
    assert result["model_version"] == "test-1"
    assert len(result["top_contributing_features"]) == 5


def test_logreg_checksum_tamper_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    save_model(path, logreg_payload())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["model"]["intercept"] = 100.0
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="checksum"):
        load_model(path)


def test_logreg_schema_mismatch_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    save_model(path, logreg_payload(features=["only_one"]))
    with pytest.raises(ValueError):
        load_model(path)


def test_invalid_bands_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    save_model(path, logreg_payload(bands={"low": 0.8, "high": 0.2}))
    with pytest.raises(ValueError):
        load_model(path)


def test_rf_round_trip_with_checksum(tmp_path: Path) -> None:
    features = np.random.default_rng(42).random((40, len(FEATURE_NAMES)))
    labels = np.asarray([0, 1] * 20)
    estimator = RandomForestClassifier(n_estimators=5, random_state=42).fit(features, labels)
    path = tmp_path / "model.joblib"
    payload = {
        "version": "rf-test-1",
        "threshold": 0.5,
        "bands": {"low": 0.4, "high": 0.7},
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "scikit_learn_version": sklearn.__version__,
    }
    digest = save_rf_model(path, estimator, payload)
    model = load_rf_model(path)
    result = model.predict("https://example.org/")

    assert digest == path.with_name(path.name + ".sha256").read_text().strip()
    assert result["band"] in {"likely_legitimate", "suspicious", "likely_phishing"}
    assert 0 <= result["model_score"] <= 1


def test_rf_compressed_round_trip_preserves_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    features = rng.random((80, len(FEATURE_NAMES)))
    labels = np.asarray([0, 1] * 40)
    estimator = RandomForestClassifier(n_estimators=8, random_state=7).fit(features, labels)
    path = tmp_path / "model.joblib"
    payload = {
        "version": "rf-compressed-1",
        "threshold": 0.5,
        "bands": {"low": 0.4, "high": 0.7},
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "scikit_learn_version": sklearn.__version__,
    }
    digest = save_rf_model(path, estimator, payload, compress=3)
    model = load_rf_model(path)
    sample = rng.random((20, len(FEATURE_NAMES)))

    assert digest == path.with_name(path.name + ".sha256").read_text().strip()
    assert model.version == "rf-compressed-1"
    np.testing.assert_array_equal(
        estimator.predict_proba(sample), model.estimator.predict_proba(sample)
    )


def test_rf_checksum_tamper_rejected(tmp_path: Path) -> None:
    estimator = RandomForestClassifier(n_estimators=2, random_state=42).fit(
        np.zeros((4, len(FEATURE_NAMES))), [0, 1, 0, 1]
    )
    path = tmp_path / "model.joblib"
    save_rf_model(
        path,
        estimator,
        {
            "version": "rf-test-1",
            "threshold": 0.5,
            "bands": {"low": 0.4, "high": 0.7},
            "feature_names": list(FEATURE_NAMES),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "scikit_learn_version": sklearn.__version__,
        },
    )
    path.with_name(path.name + ".sha256").write_text("0" * 64 + "\n", encoding="ascii")

    with pytest.raises(ValueError, match="checksum"):
        load_rf_model(path)
