import numpy as np
import pytest

from phishing_url_detector.features import (
    FEATURE_NAMES,
    extract_features,
    extract_registrable_domain,
    hostname_of,
    make_extractor,
    redact_url,
)


def test_features_are_deterministic() -> None:
    url = "https://xn--example-9d0b.example/login?ref=4"
    first = extract_features(url)
    assert np.array_equal(first, extract_features(url))
    assert len(first) == len(FEATURE_NAMES)
    assert first[FEATURE_NAMES.index("has_punycode")] == 1
    assert first[FEATURE_NAMES.index("uses_https")] == 1
    assert first[FEATURE_NAMES.index("starts_with_www")] == 0
    assert hostname_of(url) == "xn--example-9d0b.example"


def test_starts_with_www_is_lexical_only() -> None:
    with_www = extract_features("https://www.example.org/path")
    without_www = extract_features("https://example.org/path")
    assert with_www[FEATURE_NAMES.index("starts_with_www")] == 1
    assert without_www[FEATURE_NAMES.index("starts_with_www")] == 0


def test_redact_url_removes_query_values_and_fragments() -> None:
    assert (
        redact_url("https://example.org/login?token=SECRET&user=alice")
        == "https://example.org/login?token=REDACTED&user=REDACTED"
    )
    assert redact_url("https://example.org/path#access_token=SECRET") == "https://example.org/path"
    assert redact_url("https://example.org/path") == "https://example.org/path"


def test_registrable_domain_uses_bundled_snapshot() -> None:
    extractor = make_extractor()
    assert extractor.suffix_list_urls == ()
    assert extractor.cache_dir is None

    assert extract_registrable_domain("https://login.example.co.uk/path?q=1") == "example.co.uk"
    assert extract_registrable_domain("https://a.b.example.org/x") == "example.org"
    assert extract_registrable_domain("https://foo.github.io/x") == "foo.github.io"
    assert extract_registrable_domain("http://192.0.2.1/x") == "192.0.2.1"
    assert extract_registrable_domain("https://localhost/x") == "localhost"


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://user:pass@example.org/",
        "http://example.org:99999/",
        "http://exa mple.org/",
        "http://",
        "https://example.org/\n",
        "http://[::1",
    ],
)
def test_rejects_invalid_url(url: str) -> None:
    with pytest.raises(ValueError):
        extract_features(url)
