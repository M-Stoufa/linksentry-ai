import json
from pathlib import Path

from phishing_url_detector.artifact import load_any_model
from phishing_url_detector.training import TrainingConfig, train


def write_dataset(path: Path) -> Path:
    rows = ["URL,label"]
    for index in range(40):
        rows.append(f"https://portal{index}.example{index}.org/help,1")
        rows.append(f"http://verify-account{index}.example{index}.net/login,0")
    rows.append("https://portal0.example0.org/help,1")
    rows.append("https://example.com:bad,0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def write_config(path: Path) -> Path:
    document = json.loads(Path("configs/training.json").read_text(encoding="utf-8"))
    document["rf_n_estimators"] = 10
    document["min_band_support"] = 2
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_training_round_trip_with_real_artifacts(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "dataset.csv")
    config = write_config(tmp_path / "training.json")
    artifact = tmp_path / "model.json"
    quarantine = tmp_path / "quarantine.json"

    metadata = train(
        dataset,
        artifact,
        config,
        version="test-1",
        quarantine_path=quarantine,
    )

    assert metadata["model_version"] == "test-1"
    assert metadata["algorithm"] in {"logistic_regression", "random_forest"}
    assert metadata["split"]["group_overlap"] == 0
    assert metadata["dataset"]["usable_rows"] == 80
    assert metadata["dataset"]["quarantine"]["counts"] == {
        "duplicate_url": 1,
        "unparsable_url": 1,
    }
    assert metadata["test"]["binary"]["support"] == {"legitimate": 6, "phishing": 6}

    artifact_path = Path(metadata["artifact"]["path"])
    assert artifact_path.is_file()
    assert artifact_path.with_name(artifact_path.name + ".metadata.json").is_file()
    model = load_any_model(artifact_path)
    result = model.predict("https://example.org/")
    assert result["model_version"] == "test-1"
    assert result["band"] in {"likely_legitimate", "suspicious", "likely_phishing"}
    assert 0 <= result["model_score"] <= 1


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    document = json.loads(Path("configs/training.json").read_text(encoding="utf-8"))
    document["unknown"] = 1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    try:
        TrainingConfig.load(path)
    except ValueError as exc:
        assert "keys" in str(exc)
    else:
        raise AssertionError("unknown config keys must be rejected")
