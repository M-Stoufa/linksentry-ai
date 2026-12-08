from pathlib import Path

import pytest

from phishing_url_detector.features import parse_url
from scripts.evaluate_sanity_set import load_fixture, wilson_interval

FIXTURE = Path("tests/fixtures/sanity_urls.csv")


def test_sanity_fixture_is_valid() -> None:
    rows = load_fixture(FIXTURE)

    assert 150 <= len(rows) <= 500
    assert len({row["url"] for row in rows}) == len(rows)
    assert {row["label"] for row in rows} == {"0", "1"}
    assert {row["origin"] for row in rows} == {"original", "expanded"}
    assert {row["category"] for row in rows} >= {
        "legit_deep_link",
        "legit_no_www",
        "legit_long_query",
        "legit_www_no_path",
        "constructed_phishing",
        "legit_subdomain",
        "phish_ip_host",
        "phish_punycode",
        "phish_path_keywords",
    }


def test_wilson_interval_bounds_a_known_proportion() -> None:
    low, high = wilson_interval(32, 40)

    assert low == pytest.approx(0.6524, abs=0.001)
    assert high == pytest.approx(0.8948, abs=0.001)
    assert 0.0 <= low < 32 / 40 < high <= 1.0


def test_wilson_interval_handles_extremes() -> None:
    assert wilson_interval(0, 10) == (0.0, pytest.approx(0.2775, abs=0.001))
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=0.001)
    assert high == pytest.approx(1.0)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_sanity_fixture_contains_only_http_urls() -> None:
    rows = load_fixture(FIXTURE)

    assert all(row["url"].startswith(("http://", "https://")) for row in rows)
    assert all(parse_url(row["url"]).scheme in {"http", "https"} for row in rows)


def test_sanity_fixture_rejects_wrong_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("url,label\nhttps://example.org/,0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="columns"):
        load_fixture(path)
