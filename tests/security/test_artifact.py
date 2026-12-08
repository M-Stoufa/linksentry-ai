import json
from pathlib import Path

import pytest

from phishing_url_detector.artifact import load_model


def test_corrupt_artifact_rejected(tmp_path: Path) -> None:
    artifact = tmp_path / "model.json"
    artifact.write_text(
        json.dumps({"format": "phishing-url-logreg-v1", "model": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_model(artifact)


def test_pickle_is_never_loaded(tmp_path: Path) -> None:
    artifact = tmp_path / "model.json"
    artifact.write_bytes(b"\x80\x04malicious pickle payload")
    with pytest.raises(ValueError):
        load_model(artifact)
