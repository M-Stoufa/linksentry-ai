"""Dataset loading, cleaning, quarantine, and registrable-domain grouping.

The raw UCI file is never modified. Rows that cannot be used are recorded as
hashes in a quarantine report; raw URL strings are not written to Git.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import Any

import pandas as pd
import tldextract

from phishing_url_detector.features import make_extractor, parse_url

URL_COLUMN = "URL"
LABEL_COLUMN = "label"
LABEL_MAPPING = "1 = legitimate, 0 = phishing (UCI); internal 1 = phishing"
MAXIMUM_ROWS = 500_000
MAXIMUM_DATASET_BYTES = 134_217_728


@dataclass(frozen=True)
class DatasetRow:
    url: str
    label: int
    group: str


@dataclass(frozen=True)
class PreparedDataset:
    rows: list[DatasetRow]
    dataset_sha256: str
    total_rows: int
    valid_rows: int
    unique_urls: int
    source_label_counts: dict[str, int]
    label_counts: dict[str, int]
    quarantine_counts: dict[str, int]
    quarantine_hashes: dict[str, list[str]]
    quarantine_details: dict[str, dict[str, int]]
    group_count: int
    largest_groups: list[dict[str, Any]]

    def quarantine_summary(self) -> dict[str, Any]:
        return {
            "counts": self.quarantine_counts,
            "details": self.quarantine_details,
            "hashed_urls": sum(len(hashes) for hashes in self.quarantine_hashes.values()),
        }

    def write_quarantine(self, path: Path) -> None:
        payload = {
            "counts": self.quarantine_counts,
            "details": self.quarantine_details,
            "hashes": self.quarantine_hashes,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_url(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def group_key(host: str, extractor: tldextract.TLDExtract) -> str:
    """Registrable domain, with IP hosts and empty results kept as the host."""
    if not host:
        return ""
    try:
        ip_address(host)
        return host
    except ValueError:
        pass
    result = extractor.extract_str(host)
    return result.top_domain_under_public_suffix or host


def prepare_dataset(
    path: Path,
    maximum_rows: int = MAXIMUM_ROWS,
    maximum_dataset_bytes: int = MAXIMUM_DATASET_BYTES,
) -> PreparedDataset:
    if not path.is_file():
        raise ValueError("Dataset file is missing")
    if path.stat().st_size > maximum_dataset_bytes:
        raise ValueError("Dataset exceeds the configured byte limit")

    digest = sha256_file(path)
    frame = pd.read_csv(
        path,
        usecols=[URL_COLUMN, LABEL_COLUMN],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    total_rows = len(frame)
    if total_rows < 30 or total_rows > maximum_rows:
        raise ValueError("Dataset must have 30 to maximum_rows records")

    urls = frame[URL_COLUMN].astype(str)
    labels = frame[LABEL_COLUMN].str.strip()
    source_label_counts = Counter(labels.tolist())

    quarantine_counts: Counter[str] = Counter()
    quarantine_hashes: defaultdict[str, list[str]] = defaultdict(list)
    quarantine_details: defaultdict[str, Counter[str]] = defaultdict(Counter)

    def quarantine(reason: str, url: str, detail: str | None = None) -> None:
        quarantine_counts[reason] += 1
        quarantine_hashes[reason].append(hash_url(url))
        if detail:
            quarantine_details[reason][detail] += 1

    valid_rows: list[tuple[str, str]] = []
    for url, label in zip(urls, labels, strict=True):
        if not url:
            quarantine("empty_url", url)
            continue
        if not label:
            quarantine("empty_label", url)
            continue
        if label not in {"0", "1"}:
            quarantine("invalid_label", url, label)
            continue
        valid_rows.append((url, label))

    by_url: dict[str, list[str]] = defaultdict(list)
    for url, label in valid_rows:
        by_url[url].append(label)

    unique_rows: list[tuple[str, str]] = []
    for url, url_labels in by_url.items():
        if len(set(url_labels)) > 1:
            for _ in url_labels:
                quarantine("conflicting_label", url)
            continue
        for _ in url_labels[1:]:
            quarantine("duplicate_url", url)
        unique_rows.append((url, url_labels[0]))

    extractor = make_extractor()
    host_cache: dict[str, str] = {}
    rows: list[DatasetRow] = []
    for url, raw_label in unique_rows:
        try:
            parsed = parse_url(url)
        except ValueError as exc:
            quarantine("unparsable_url", url, str(exc))
            continue
        host = (parsed.hostname or "").lower()
        group = host_cache.get(host)
        if group is None:
            group = group_key(host, extractor)
            host_cache[host] = group
        rows.append(DatasetRow(url=url, label=1 if raw_label == "0" else 0, group=group))

    if len({row.label for row in rows}) != 2:
        raise ValueError("Both classes are required after cleaning")

    group_stats: dict[str, Counter[str]] = {}
    for row in rows:
        group_stats.setdefault(row.group, Counter())[
            "phishing" if row.label == 1 else "legitimate"
        ] += 1
    largest_groups = [
        {
            "group": group,
            "rows": sum(counts.values()),
            "legitimate": counts.get("legitimate", 0),
            "phishing": counts.get("phishing", 0),
        }
        for group, counts in sorted(
            group_stats.items(), key=lambda item: (-sum(item[1].values()), item[0])
        )[:20]
    ]

    return PreparedDataset(
        rows=rows,
        dataset_sha256=digest,
        total_rows=total_rows,
        valid_rows=len(valid_rows),
        unique_urls=len(by_url),
        source_label_counts=dict(source_label_counts),
        label_counts={
            "legitimate": sum(1 for row in rows if row.label == 0),
            "phishing": sum(1 for row in rows if row.label == 1),
        },
        quarantine_counts=dict(quarantine_counts),
        quarantine_hashes=dict(quarantine_hashes),
        quarantine_details={key: dict(value) for key, value in quarantine_details.items()},
        group_count=len(group_stats),
        largest_groups=largest_groups,
    )
