"""Tests for loading saved evaluation reports into the UI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phishing_url_detector import reports


def test_project_root_is_the_repository() -> None:
    assert (reports.PROJECT_ROOT / "pyproject.toml").is_file()
    assert (reports.PROJECT_ROOT / "docs").is_dir()


def test_loading_is_independent_of_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    model_report, sanity_report, error = reports.load_ui_reports()
    assert error is None
    assert model_report is not None
    assert sanity_report is not None
    assert model_report["version"]
    assert sanity_report["rows"] > 0


def test_missing_reports_are_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path)
    with pytest.raises(reports.ReportUnavailable, match="missing"):
        reports.load_model_performance()
    with pytest.raises(reports.ReportUnavailable, match="missing"):
        reports.load_sanity_performance()


def test_malformed_model_report_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / reports.MODEL_SUMMARY_FILENAME).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path)
    with pytest.raises(reports.ReportUnavailable, match="validation"):
        reports.load_model_performance()


def test_non_object_report_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / reports.MODEL_SUMMARY_FILENAME).write_text("[]", encoding="utf-8")
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path)
    with pytest.raises(reports.ReportUnavailable, match="JSON object"):
        reports.load_model_performance()


def test_inverted_band_thresholds_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _, error = reports.load_ui_reports()
    assert error is None
    assert report is not None
    path = tmp_path / reports.MODEL_SUMMARY_FILENAME
    path.write_text(
        json.dumps(
            {
                "version": report["version"],
                "trees": report["trees"],
                "artifact": report["artifact"],
                "artifact_bytes": report["artifact_bytes"],
                "artifact_mib": report["artifact_mib"],
                "bands": {"binary": 0.5, "low": 0.8, "high": 0.9},
                "validation": report["validation"],
                "test": report["test"],
                "test_bands": report["test_bands"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path)
    with pytest.raises(reports.ReportUnavailable, match="low <= binary <= high"):
        reports.load_model_performance()
