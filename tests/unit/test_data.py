import hashlib
import json
from pathlib import Path

from phishing_url_detector.data import group_key, make_extractor, prepare_dataset


def build_dataset(path: Path) -> Path:
    rows = ["URL,label"]
    for index in range(15):
        rows.append(f"https://site{index}.example{index}.org/path,1")
        rows.append(f"http://login{index}.example{index}.net/verify,0")
    rows.append("https://site0.example0.org/path,1")
    rows.append("https://site0.example0.org/path,1")
    rows.append("https://conflict.example.org/x,0")
    rows.append("https://conflict.example.org/x,1")
    rows.append("https://example.com:bad,0")
    rows.append("ftp://files.example.com,1")
    rows.append("https://bad.example.org,2")
    rows.append(",1")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_label_mapping_and_usable_rows(tmp_path: Path) -> None:
    prepared = prepare_dataset(build_dataset(tmp_path / "dataset.csv"))

    assert prepared.total_rows == 38
    assert prepared.valid_rows == 36
    assert prepared.unique_urls == 33
    assert len(prepared.rows) == 30
    assert prepared.label_counts == {"legitimate": 15, "phishing": 15}
    assert all(row.label == (1 if row.url.startswith("http://") else 0) for row in prepared.rows)


def test_quarantine_counts(tmp_path: Path) -> None:
    prepared = prepare_dataset(build_dataset(tmp_path / "dataset.csv"))

    assert prepared.quarantine_counts == {
        "duplicate_url": 2,
        "conflicting_label": 2,
        "unparsable_url": 2,
        "invalid_label": 1,
        "empty_url": 1,
    }
    assert prepared.quarantine_summary()["hashed_urls"] == 8
    assert prepared.quarantine_details["unparsable_url"]


def test_quarantine_report_contains_hashes_not_urls(tmp_path: Path) -> None:
    prepared = prepare_dataset(build_dataset(tmp_path / "dataset.csv"))
    output = tmp_path / "quarantine.json"
    prepared.write_quarantine(output)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["counts"]["duplicate_url"] == 2
    assert all(len(value) == 64 for values in payload["hashes"].values() for value in values)
    assert "example.org" not in output.read_text(encoding="utf-8")


def test_dataset_hash(tmp_path: Path) -> None:
    path = build_dataset(tmp_path / "dataset.csv")
    prepared = prepare_dataset(path)

    assert prepared.dataset_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_group_key_uses_private_domains_and_ip_fallback() -> None:
    extractor = make_extractor()

    assert group_key("a.b.weeblysite.com", extractor) == "weeblysite.com"
    assert group_key("www.example.co.uk", extractor) == "example.co.uk"
    assert group_key("s3.amazonaws.com", extractor) == "s3.amazonaws.com"
    assert group_key("192.0.2.1", extractor) == "192.0.2.1"
    assert group_key("", extractor) == ""


def test_largest_groups_include_class_mix(tmp_path: Path) -> None:
    prepared = prepare_dataset(build_dataset(tmp_path / "dataset.csv"))

    assert prepared.group_count == 30
    assert all(group["rows"] == 1 for group in prepared.largest_groups)
