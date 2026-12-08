from pathlib import Path

import pytest

from phishing_url_detector.artifact import Model, load_model, save_model
from phishing_url_detector.features import FEATURE_NAMES


@pytest.fixture
def model(tmp_path: Path) -> Model:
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
    save_model(path, payload)
    return load_model(path)
