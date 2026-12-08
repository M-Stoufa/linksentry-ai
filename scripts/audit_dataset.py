#!/usr/bin/env python3
"""Phase 2 step 0 audit of the UCI PhiUSIIL dataset.

Reads only the raw URL and label columns, performs no network I/O, and writes
aggregate counts. Raw URL strings are never written to the report.

Usage:
    .venv/bin/python scripts/audit_dataset.py \
        --csv data/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
        --json data/processed/audit.json \
        --markdown docs/01-data-audit.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult

import numpy as np
import pandas as pd
import tldextract

from phishing_url_detector.features import parse_url

SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
EXPECTED_COUNTS = {"legitimate": 134_850, "phishing": 100_945}
CLASS_NAMES = {1: "legitimate", 0: "phishing"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_extractor() -> tldextract.TLDExtract:
    # Empty suffix_list_urls forces the bundled snapshot; no network access.
    return tldextract.TLDExtract(
        suffix_list_urls=(),
        include_psl_private_domains=True,
        cache_dir=None,
    )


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


def length_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "min": 0, "max": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": round(float(array.mean()), 2),
        "median": round(float(np.median(array)), 2),
        "p90": round(float(np.percentile(array, 90)), 2),
        "p99": round(float(np.percentile(array, 99)), 2),
        "min": int(array.min()),
        "max": int(array.max()),
    }


def share(count: int, total: int) -> float:
    return round(count / total, 6) if total else 0.0


def audit(csv_path: Path) -> dict[str, Any]:
    frame = pd.read_csv(
        csv_path,
        usecols=["URL", "label"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    total_rows = len(frame)
    labels = frame["label"].str.strip()
    urls = frame["URL"].astype(str)

    label_counts = Counter(labels.tolist())
    other_labels = {key: value for key, value in label_counts.items() if key not in {"0", "1"}}

    grouped = frame.assign(label=labels).groupby("URL")["label"]
    conflict_mask = grouped.transform("nunique") > 1
    conflict_urls = int(frame.loc[conflict_mask, "URL"].nunique())
    conflict_rows = int(conflict_mask.sum())
    duplicate_rows = total_rows - int(frame["URL"].nunique())
    exact_duplicate_rows = total_rows - len(frame.drop_duplicates(subset=["URL", "label"]))

    extractor = make_extractor()
    host_cache: dict[str, str] = {}
    platform_counts: dict[str, Counter[str]] = {}
    rejection_reasons: Counter[str] = Counter()
    schemes: Counter[str] = Counter()
    per_class: dict[str, dict[str, Any]] = {
        name: {
            "rows": 0,
            "parsed": 0,
            "no_path": 0,
            "starts_with_www": 0,
            "https": 0,
            "all_three": 0,
            "url_lengths": [],
            "path_lengths": [],
        }
        for name in CLASS_NAMES.values()
    }

    for url, raw_label in zip(urls, labels, strict=True):
        class_name = CLASS_NAMES.get(int(raw_label)) if raw_label in {"0", "1"} else None
        if class_name is None:
            continue
        stats = per_class[class_name]
        stats["rows"] += 1
        stats["url_lengths"].append(len(url))

        match = SCHEME_RE.match(url)
        schemes[match.group(0).lower() if match else "none"] += 1

        try:
            parsed: SplitResult = parse_url(url)
        except ValueError as exc:
            rejection_reasons[str(exc)] += 1
            continue

        stats["parsed"] += 1
        host = (parsed.hostname or "").lower()
        path = parsed.path
        no_path = path in {"", "/"}
        is_www = host.startswith("www.")
        is_https = parsed.scheme.lower() == "https"
        if no_path:
            stats["no_path"] += 1
        if is_www:
            stats["starts_with_www"] += 1
        if is_https:
            stats["https"] += 1
        if no_path and is_www and is_https:
            stats["all_three"] += 1
        stats["path_lengths"].append(len(path))

        if host not in host_cache:
            host_cache[host] = group_key(host, extractor)
        key = host_cache[host]
        platform_counts.setdefault(key, Counter())[class_name] += 1

    class_summary = {}
    for name, stats in per_class.items():
        parsed = stats["parsed"]
        class_summary[name] = {
            "rows": stats["rows"],
            "parsed": parsed,
            "no_path": stats["no_path"],
            "no_path_share": share(stats["no_path"], parsed),
            "starts_with_www": stats["starts_with_www"],
            "starts_with_www_share": share(stats["starts_with_www"], parsed),
            "https": stats["https"],
            "https_share": share(stats["https"], parsed),
            "all_three": stats["all_three"],
            "all_three_share": share(stats["all_three"], parsed),
            "url_length": length_stats(stats["url_lengths"]),
            "path_length": length_stats(stats["path_lengths"]),
        }

    platforms = []
    for key, counts in platform_counts.items():
        total = sum(counts.values())
        platforms.append(
            {
                "platform": key,
                "rows": total,
                "share": share(total, total_rows),
                "legitimate": counts.get("legitimate", 0),
                "phishing": counts.get("phishing", 0),
            }
        )
    platforms.sort(key=lambda item: (-item["rows"], item["platform"]))

    warnings = []
    for name, expected in EXPECTED_COUNTS.items():
        actual = class_summary[name]["rows"]
        if actual != expected:
            warnings.append(
                f"{name} count is {actual:,} "
                f"(UCI record: {expected:,}, delta {actual - expected:+,})"
            )
    rejected = sum(rejection_reasons.values())
    if rejected:
        warnings.append(
            f"{rejected:,} rows ({share(rejected, total_rows):.4%}) are rejected by the parser"
        )
    no_scheme = schemes.get("none", 0)
    if no_scheme:
        warnings.append(f"{no_scheme:,} rows have no explicit scheme")
    if conflict_urls:
        warnings.append(f"{conflict_urls:,} duplicate URLs have conflicting labels")
    if other_labels:
        warnings.append(f"unexpected label values: {other_labels}")
    if platforms and platforms[0]["share"] > 0.01:
        warnings.append(
            f"largest domain group {platforms[0]['platform']} holds "
            f"{platforms[0]['share']:.2%} of rows"
        )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": {
            "path": str(csv_path),
            "bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
            "columns": len(pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig").columns),
            "label_column": "label",
            "label_mapping": "1 = legitimate, 0 = phishing (UCI)",
        },
        "rows": total_rows,
        "class_counts": {
            "legitimate": class_summary["legitimate"]["rows"],
            "phishing": class_summary["phishing"]["rows"],
        },
        "integrity": {
            "unique_urls": int(frame["URL"].nunique()),
            "duplicate_rows_beyond_first": duplicate_rows,
            "exact_duplicate_rows": exact_duplicate_rows,
            "conflicting_urls": conflict_urls,
            "conflicting_rows": conflict_rows,
            "empty_urls": int((urls.str.len() == 0).sum()),
            "empty_labels": int((labels.str.len() == 0).sum()),
            "other_labels": other_labels,
        },
        "schemes": dict(schemes.most_common()),
        "parser": {
            "accepted": total_rows - rejected,
            "rejected": rejected,
            "rejection_share": share(rejected, total_rows),
            "reasons": dict(rejection_reasons.most_common()),
        },
        "class_summary": class_summary,
        "top_platforms": platforms[:20],
        "largest_groups": platforms[:20],
        "psl": {
            "tldextract_version": tldextract.__version__,
            "suffix_list_urls": "disabled (bundled snapshot)",
            "include_psl_private_domains": True,
        },
        "warnings": warnings,
    }


def _format_count(value: int) -> str:
    return f"{value:,}"


def render_markdown(report: dict[str, Any]) -> str:
    source = report["source"]
    integrity = report["integrity"]
    parser = report["parser"]
    classes = report["class_summary"]

    lines = [
        "# UCI PhiUSIIL data audit (Phase 2, step 0)",
        "",
        f"Generated {report['generated_at']} by `scripts/audit_dataset.py`. "
        "Aggregate counts only; no raw URL strings are written here.",
        "",
        "## Source",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| File | `{source['path']}` |",
        f"| Size | {_format_count(source['bytes'])} bytes |",
        f"| SHA-256 | `{source['sha256']}` |",
        f"| Columns | {source['columns']} |",
        f"| Label column | `{source['label_column']}` |",
        f"| Label mapping | {source['label_mapping']} |",
        "",
        "## Class balance",
        "",
        "| Class | Rows | Share | UCI record | Delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("legitimate", "phishing"):
        rows = report["class_counts"][name]
        expected = EXPECTED_COUNTS[name]
        lines.append(
            f"| {name} | {_format_count(rows)} | {share(rows, report['rows']):.2%} | "
            f"{_format_count(expected)} | {rows - expected:+,} |"
        )

    lines += [
        "",
        "## Integrity",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Unique URLs | {_format_count(integrity['unique_urls'])} |",
        f"| Duplicate rows beyond first | "
        f"{_format_count(integrity['duplicate_rows_beyond_first'])} |",
        f"| Exact duplicate rows (URL + label) | "
        f"{_format_count(integrity['exact_duplicate_rows'])} |",
        f"| URLs with conflicting labels | {_format_count(integrity['conflicting_urls'])} |",
        f"| Rows in conflicting groups | {_format_count(integrity['conflicting_rows'])} |",
        f"| Empty URLs | {_format_count(integrity['empty_urls'])} |",
        f"| Empty labels | {_format_count(integrity['empty_labels'])} |",
        f"| Other label values | {integrity['other_labels'] or 'none'} |",
        "",
        "## Scheme coverage",
        "",
        "| Scheme prefix | Rows |",
        "|---|---:|",
    ]
    for scheme, count in report["schemes"].items():
        lines.append(f"| {scheme} | {_format_count(count)} |")

    lines += [
        "",
        "## Parser",
        "",
        f"Accepted: **{_format_count(parser['accepted'])}** · "
        f"Rejected: **{_format_count(parser['rejected'])}** "
        f"({parser['rejection_share']:.4%})",
        "",
        "| Rejection reason | Rows |",
        "|---|---:|",
    ]
    for reason, count in parser["reasons"].items():
        lines.append(f"| {reason} | {_format_count(count)} |")

    lines += [
        "",
        "## Structural shortcuts (Section 4.3)",
        "",
        "Shares use parsed rows only. `no path` means an empty path or `/`.",
        "",
        "| Metric | Legitimate | Phishing |",
        "|---|---:|---:|",
    ]
    for metric, key in (
        ("Parsed rows", "parsed"),
        ("No path", "no_path"),
        ("No path share", "no_path_share"),
        ("Starts with `www.`", "starts_with_www"),
        ("Starts with `www.` share", "starts_with_www_share"),
        ("HTTPS", "https"),
        ("HTTPS share", "https_share"),
        ("HTTPS + `www.` + no path", "all_three"),
        ("HTTPS + `www.` + no path share", "all_three_share"),
    ):
        legit = classes["legitimate"][key]
        phish = classes["phishing"][key]
        if isinstance(legit, float):
            lines.append(f"| {metric} | {legit:.2%} | {phish:.2%} |")
        else:
            lines.append(f"| {metric} | {_format_count(legit)} | {_format_count(phish)} |")

    lines += [
        "",
        "### URL and path lengths",
        "",
        "| Metric | Legitimate URL | Phishing URL | Legitimate path | Phishing path |",
        "|---|---:|---:|---:|---:|",
    ]
    for stat in ("count", "mean", "median", "p90", "p99", "min", "max"):
        values = [
            classes["legitimate"]["url_length"][stat],
            classes["phishing"]["url_length"][stat],
            classes["legitimate"]["path_length"][stat],
            classes["phishing"]["path_length"][stat],
        ]
        formatted = [
            f"{value:.2f}" if isinstance(value, float) else _format_count(value) for value in values
        ]
        lines.append(f"| {stat} | {' | '.join(formatted)} |")

    lines += [
        "",
        "## Top 20 registrable-domain groups",
        "",
        "Grouping uses `tldextract` with private domains and the bundled PSL snapshot; "
        "IP hosts and empty registered domains fall back to the full hostname.",
        "",
        "| Group | Rows | Share | Legitimate | Phishing |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report["top_platforms"]:
        lines.append(
            f"| `{item['platform']}` | {_format_count(item['rows'])} | {item['share']:.2%} | "
            f"{_format_count(item['legitimate'])} | {_format_count(item['phishing'])} |"
        )

    lines += ["", "## Warnings", ""]
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("- None.")

    lines += [
        "",
        "## Notes",
        "",
        "- Raw URLs are not included in this report or committed to Git.",
        "- Webpage-derived columns are deliberately ignored; the model uses URL text only.",
        "- Parser rejection reasons come from the Candidate A parser; rows rejected here are "
        "quarantined rather than allowed to abort training.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"),
    )
    parser.add_argument("--json", type=Path, default=Path("data/processed/audit.json"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/01-data-audit.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = audit(args.csv)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(report), encoding="utf-8")

    print(f"rows: {report['rows']:,}")
    print(f"classes: {report['class_counts']}")
    print(f"parser rejected: {report['parser']['rejected']:,}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"wrote {args.json} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
