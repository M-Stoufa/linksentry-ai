from pathlib import Path

from scripts.audit_dataset import audit

HEADER = "URL,label\n"
ROWS = [
    "https://www.example.com,1",
    "https://example.com/deep/path?q=1,1",
    "https://www.example.com,1",
    "http://login.example.net/verify,0",
    "https://example.com:bad,0",
    "ftp://files.example.com,1",
    "https://sub.example.org,0",
]


def write_fixture(path: Path) -> Path:
    path.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    return path


def test_audit_counts_and_integrity(tmp_path: Path) -> None:
    report = audit(write_fixture(tmp_path / "sample.csv"))

    assert report["rows"] == 7
    assert report["class_counts"] == {"legitimate": 4, "phishing": 3}
    assert report["integrity"]["unique_urls"] == 6
    assert report["integrity"]["duplicate_rows_beyond_first"] == 1
    assert report["integrity"]["exact_duplicate_rows"] == 1
    assert report["integrity"]["conflicting_urls"] == 0
    assert report["integrity"]["empty_urls"] == 0


def test_audit_parser_and_scheme_coverage(tmp_path: Path) -> None:
    report = audit(write_fixture(tmp_path / "sample.csv"))

    assert report["parser"]["rejected"] == 2
    assert report["schemes"]["https://"] == 5
    assert report["schemes"]["http://"] == 1
    assert report["schemes"]["ftp://"] == 1


def test_audit_structural_shortcut_counts(tmp_path: Path) -> None:
    report = audit(write_fixture(tmp_path / "sample.csv"))

    legit = report["class_summary"]["legitimate"]
    phishing = report["class_summary"]["phishing"]

    assert legit["parsed"] == 3
    assert legit["no_path"] == 2
    assert legit["starts_with_www"] == 2
    assert legit["https"] == 3
    assert legit["all_three"] == 2

    assert phishing["parsed"] == 2
    assert phishing["no_path"] == 1
    assert phishing["starts_with_www"] == 0
    assert phishing["https"] == 1
    assert phishing["all_three"] == 0
