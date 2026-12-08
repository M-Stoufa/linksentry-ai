"""Deterministic URL-only features. This module never performs network I/O."""

from __future__ import annotations

from collections import Counter
from ipaddress import ip_address
from math import log2
from urllib.parse import SplitResult, urlsplit

import numpy as np
import tldextract

FEATURE_NAMES = (
    "url_length",
    "hostname_length",
    "dot_count",
    "subdomain_count",
    "digit_ratio",
    "special_character_ratio",
    "uses_https",
    "host_is_ip",
    "suspicious_keyword_count",
    "path_length",
    "query_length",
    "url_entropy",
    "has_punycode",
    "hyphen_count",
    "at_count",
    "percent_count",
    "starts_with_www",
)
FEATURE_SCHEMA_VERSION = "url-lexical-v2"
SUSPICIOUS_KEYWORDS = ("login", "verify", "account", "secure", "update", "password", "wallet")
MAX_URL_LENGTH = 2048


def parse_url(value: str) -> SplitResult:
    if not isinstance(value, str) or not value or len(value) > MAX_URL_LENGTH:
        raise ValueError("URL length must be between 1 and 2048 characters")
    if any(ord(char) < 33 or ord(char) == 127 for char in value):
        raise ValueError("URL contains whitespace or control characters")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port  # Validate malformed ports.
    except ValueError as exc:
        raise ValueError("Malformed URL") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise ValueError("Only absolute HTTP(S) URLs with a hostname are supported")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Embedded URL credentials are not supported")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    if len(hostname) > 253 or hostname.startswith(".") or hostname.endswith("."):
        raise ValueError("Invalid hostname")
    try:
        ascii_host = hostname.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError("Invalid hostname encoding") from exc
    if any(len(label) > 63 or not label for label in ascii_host.split(".")):
        raise ValueError("Invalid hostname labels")
    return parsed


def hostname_of(value: str) -> str:
    return (parse_url(value).hostname or "").lower()


def _entropy(value: str) -> float:
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * log2(count / length) for count in counts.values())


def extract_features(value: str) -> np.ndarray:
    parsed = parse_url(value)
    hostname = (parsed.hostname or "").lower()
    try:
        ip_address(hostname)
        is_ip = 1.0
    except ValueError:
        is_ip = 0.0
    lowered = value.lower()
    special = sum(not char.isalnum() for char in value)
    features = (
        len(value),
        len(hostname),
        hostname.count("."),
        max(0, hostname.count(".") - 1),
        sum(char.isdigit() for char in value) / len(value),
        special / len(value),
        float(parsed.scheme.lower() == "https"),
        is_ip,
        sum(lowered.count(word) for word in SUSPICIOUS_KEYWORDS),
        len(parsed.path),
        len(parsed.query),
        _entropy(value),
        float("xn--" in hostname),
        value.count("-"),
        value.count("@"),
        value.count("%"),
        float(hostname.startswith("www.")),
    )
    return np.asarray(features, dtype=np.float64)


def extract_features_dict(value: str) -> dict[str, float | int | bool]:
    """Extract features as a dictionary for LLM explanation context."""
    arr = extract_features(value)
    return dict(zip(FEATURE_NAMES, arr.tolist(), strict=False))


def feature_matrix(urls: list[str]) -> np.ndarray:
    if not urls:
        raise ValueError("At least one URL is required")
    return np.vstack([extract_features(url) for url in urls])


def _looks_like_secret(value: str) -> bool:
    """Heuristic: does a path segment look like a secret token?

    Matches common patterns: base64url, hex, UUID-like, long alphanumeric strings
    with high entropy, common token prefixes.
    """
    if len(value) < 16:
        return False
    lowered = value.lower()
    # Common token prefixes (case-insensitive)
    if lowered.startswith(("eyj", "bearer_", "token_", "secret_", "key_", "api_", "auth_")):
        return True
    # Base64url-like (JWT segments, etc.)
    if all(c.isalnum() or c in "-_" for c in value) and len(value) >= 20:
        return True
    # Long hex strings (API keys, hashes)
    if all(c in "0123456789abcdefABCDEF" for c in value) and len(value) >= 32:
        return True
    # UUID-like with dashes
    if len(value) == 36 and value.count("-") == 4:
        parts = value.split("-")
        if all(len(p) in (8, 4, 4, 4, 12) for p in parts):
            return True
    return False


def redact_url(url: str) -> str:
    """Redact a URL for logging: keep structure, remove query VALUES, keep keys.

    Also redacts path segments that look like secret tokens.

    Example: https://example.com/path?user=john&token=abc -> https://example.com/path?user=REDACTED&token=REDACTED
    Example: https://example.com/reset/SECRET_TOKEN_12345 -> https://example.com/reset/REDACTED
    """
    parsed = parse_url(url)

    # Redact path segments that look like secrets
    path_segments = parsed.path.split("/")
    redacted_segments = []
    for segment in path_segments:
        if segment and _looks_like_secret(segment):
            redacted_segments.append("REDACTED")
        else:
            redacted_segments.append(segment)
    redacted_path = "/".join(redacted_segments)

    if not parsed.query:
        return f"{parsed.scheme}://{parsed.netloc}{redacted_path}"
    parts = parsed.query.split("&")
    redacted_parts = []
    for part in parts:
        if "=" in part:
            key, _ = part.split("=", 1)
            redacted_parts.append(f"{key}=REDACTED")
        else:
            redacted_parts.append(part)
    redacted_query = "&".join(redacted_parts)
    # Reconstruct URL without the fragment
    redacted = f"{parsed.scheme}://{parsed.netloc}{redacted_path}"
    if redacted_query:
        redacted += f"?{redacted_query}"
    return redacted


class _BundledExtractor(tldextract.TLDExtract):
    """Extractor restricted to the bundled PSL snapshot.

    ``cache_dir`` is exposed because tldextract does not keep the constructor
    argument as a public attribute; the regression test uses it to confirm
    that caching is disabled.
    """

    def __init__(self) -> None:
        cache_dir = None
        super().__init__(
            suffix_list_urls=(),
            cache_dir=cache_dir,
            include_psl_private_domains=True,
        )
        self.cache_dir: None = cache_dir


def make_extractor() -> _BundledExtractor:
    """Return an extractor backed only by the bundled PSL snapshot.

    Disabling the suffix-list URLs and the cache keeps this module free of
    network I/O, including when the application runs with a read-only home
    directory under systemd.
    """
    return _BundledExtractor()


_EXTRACTOR = make_extractor()


def extract_registrable_domain(url: str) -> str:
    """Extract the registrable domain (eTLD+1) from a URL.

    Uses the same bundled-snapshot tldextract logic as the dataset grouping.
    """
    parsed = parse_url(url)
    hostname = parsed.hostname or ""
    extracted = _EXTRACTOR.extract_str(hostname)
    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}"
    return hostname
