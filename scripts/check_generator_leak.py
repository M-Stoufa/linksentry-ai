"""Check for synthetic-generator leakage in the v5 dataset.

The benign class was generated from Tranco domains. A generator can leak in two
ways: the same URL can cross partitions, or the same structural template can
cross partitions while only the domain changes. The split is grouped by
registrable domain, so the first is already prevented; this script measures the
second and reports how the model behaves on templates that were not present in
training.

This is a diagnostic only. It does not select or change the model.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import numpy as np

from phishing_url_detector.artifact import RFModel, load_any_model
from phishing_url_detector.data import DatasetRow, prepare_dataset
from phishing_url_detector.features import feature_matrix, parse_url
from phishing_url_detector.splitting import SplitConfig, split_rows

DIGITS = re.compile(r"\d+")
LONG_TOKEN = re.compile(r"[A-Za-z]{12,}")


def _host_kind(host: str) -> str:
    try:
        ip_address(host)
        return "ip"
    except ValueError:
        pass
    return "www" if host.startswith("www.") else "host"


def coarse_signature(url: str) -> tuple[Any, ...]:
    parsed = parse_url(url)
    segments = [segment for segment in parsed.path.split("/") if segment]
    keys = tuple(sorted(key for key, _ in parse_qsl(parsed.query, keep_blank_values=True)))
    suffix = Path(parsed.path).suffix.lower()
    return (
        parsed.scheme,
        _host_kind((parsed.hostname or "").lower()),
        len(segments),
        keys,
        suffix,
    )


def fine_signature(url: str) -> tuple[Any, ...]:
    parsed = parse_url(url)
    segments = [segment for segment in parsed.path.split("/") if segment]
    normalised = []
    for segment in segments:
        value = DIGITS.sub("#", segment)
        value = LONG_TOKEN.sub("word", value)
        normalised.append(value[:32])
    keys = tuple(sorted(key for key, _ in parse_qsl(parsed.query, keep_blank_values=True)))
    suffix = Path(parsed.path).suffix.lower()
    return (
        parsed.scheme,
        _host_kind((parsed.hostname or "").lower()),
        len(segments),
        tuple(normalised),
        keys,
        suffix,
    )


def token_counts(rows: list[DatasetRow]) -> tuple[Counter[str], Counter[str]]:
    benign: Counter[str] = Counter()
    phishing: Counter[str] = Counter()
    for row in rows:
        parsed = parse_url(row.url)
        tokens = set()
        for segment in parsed.path.split("/"):
            for token in re.split(r"[^A-Za-z0-9]+", segment.lower()):
                if token:
                    tokens.add(token)
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
            tokens.add(f"?{key.lower()}")
        target = phishing if row.label == 1 else benign
        target.update(tokens)
    return benign, phishing


def _subset_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    selected_labels = labels[mask]
    selected_scores = scores[mask]
    predicted = selected_scores >= threshold
    actual = selected_labels == 1
    return {
        "rows": int(mask.sum()),
        "correct": int((predicted == actual).sum()),
        "error_rate": round(float((predicted != actual).mean()), 6) if len(actual) else None,
        "mean_score": round(float(selected_scores.mean()), 6) if len(actual) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/combined_dataset_v5.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model_v5.joblib"))
    parser.add_argument("--report", type=Path, default=Path("docs/02-generator-leak-check.md"))
    parser.add_argument("--json", type=Path, default=Path("docs/02-generator-leak-check.json"))
    args = parser.parse_args()

    prepared = prepare_dataset(
        args.dataset, maximum_rows=1_000_000, maximum_dataset_bytes=500_000_000
    )
    split = split_rows(prepared.rows, SplitConfig())

    train_urls = {row.url for row in split.train}
    validation_urls = {row.url for row in split.validation}
    test_urls = {row.url for row in split.test}
    exact_overlap = {
        "train_validation": len(train_urls & validation_urls),
        "train_test": len(train_urls & test_urls),
        "validation_test": len(validation_urls & test_urls),
    }

    train_groups = {row.group for row in split.train}
    validation_groups = {row.group for row in split.validation}
    test_groups = {row.group for row in split.test}
    group_overlap = {
        "train_validation": len(train_groups & validation_groups),
        "train_test": len(train_groups & test_groups),
        "validation_test": len(validation_groups & test_groups),
    }

    mixed_groups: dict[str, dict[str, int]] = {}
    for row in prepared.rows:
        stats = mixed_groups.setdefault(row.group, {"legitimate": 0, "phishing": 0})
        stats["phishing" if row.label == 1 else "legitimate"] += 1
    conflicting_groups = {
        group: stats
        for group, stats in mixed_groups.items()
        if stats["legitimate"] and stats["phishing"]
    }

    train_coarse = {coarse_signature(row.url) for row in split.train}
    train_fine = {fine_signature(row.url) for row in split.train}
    validation_rows = split.validation
    validation_labels = np.asarray([row.label for row in validation_rows], dtype=np.int64)
    validation_coarse_seen = np.asarray(
        [coarse_signature(row.url) in train_coarse for row in validation_rows]
    )
    validation_fine_seen = np.asarray(
        [fine_signature(row.url) in train_fine for row in validation_rows]
    )

    model = load_any_model(args.model)
    if not isinstance(model, RFModel):
        raise SystemExit("This check expects the Random Forest artifact")
    scores = model.estimator.predict_proba(feature_matrix([row.url for row in validation_rows]))[
        :, 1
    ]
    threshold = model.threshold

    seen_metrics: dict[str, Any] = {}
    for name, seen in (("coarse", validation_coarse_seen), ("fine", validation_fine_seen)):
        for label, label_name in ((0, "legitimate"), (1, "phishing")):
            label_mask = validation_labels == label
            seen_metrics[f"{name}_{label_name}_seen"] = _subset_metrics(
                validation_labels, scores, label_mask & seen, threshold
            )
            seen_metrics[f"{name}_{label_name}_unseen"] = _subset_metrics(
                validation_labels, scores, label_mask & ~seen, threshold
            )

    benign_tokens, phishing_tokens = token_counts(split.train)
    token_rows = []
    for token, benign_count in benign_tokens.most_common(200):
        phishing_count = phishing_tokens.get(token, 0)
        if benign_count < 100:
            continue
        token_rows.append(
            {
                "token": token,
                "benign_rows": benign_count,
                "phishing_rows": phishing_count,
                "benign_share": round(benign_count / (benign_count + phishing_count), 4),
            }
        )
    benign_only = sorted(
        token_rows, key=lambda item: (-item["benign_share"], -item["benign_rows"])
    )[:20]

    summary = {
        "dataset": str(args.dataset),
        "dataset_rows": len(prepared.rows),
        "model": str(args.model),
        "model_version": model.version,
        "threshold": threshold,
        "split": split.summary(),
        "exact_overlap": exact_overlap,
        "group_overlap": group_overlap,
        "conflicting_groups": len(conflicting_groups),
        "conflicting_group_examples": dict(list(conflicting_groups.items())[:10]),
        "template_coverage": {
            "coarse_seen_share_validation": round(float(validation_coarse_seen.mean()), 6),
            "fine_seen_share_validation": round(float(validation_fine_seen.mean()), 6),
            "coarse_seen_share_validation_benign": round(
                float(validation_coarse_seen[validation_labels == 0].mean()), 6
            ),
            "fine_seen_share_validation_benign": round(
                float(validation_fine_seen[validation_labels == 0].mean()), 6
            ),
        },
        "seen_metrics": seen_metrics,
        "top_benign_only_tokens": benign_only,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    def fmt(metrics: dict[str, Any]) -> str:
        if metrics["rows"] == 0:
            return "n/a"
        assert metrics["error_rate"] is not None
        return (
            f"{metrics['rows']} rows, error {metrics['error_rate']:.1%}, "
            f"mean score {metrics['mean_score']:.3f}"
        )

    lines = [
        "# Synthetic-generator leak check (dataset v5)",
        "",
        "This diagnostic checks whether the generated benign class leaks across the",
        "train/validation/test split through exact URLs, registrable domains, or repeated",
        "URL templates. It is not used for model or threshold selection.",
        "",
        f"- Dataset: `{args.dataset}` ({len(prepared.rows):,} usable rows)",
        f"- Model: `{args.model}` (version `{model.version}`, threshold `{threshold}`)",
        f"- Split: train {len(split.train):,}, validation {len(split.validation):,}, "
        f"test {len(split.test):,}",
        "",
        "## Exact and domain overlap",
        "",
        "| Check | Train–validation | Train–test | Validation–test |",
        "|---|---|---|---|",
        f"| Exact URL overlap | {exact_overlap['train_validation']} | "
        f"{exact_overlap['train_test']} | {exact_overlap['validation_test']} |",
        f"| Registrable-domain overlap | {group_overlap['train_validation']} | "
        f"{group_overlap['train_test']} | {group_overlap['validation_test']} |",
        "",
        f"Groups containing both labels in the source data: **{len(conflicting_groups)}**.",
        "These are label-noise candidates, not cross-partition leakage, because each group",
        "is still assigned to exactly one partition.",
        "",
        "## Template coverage",
        "",
        "A template is the scheme, host shape (`www`, other host, or IP), path-segment",
        "count, query-parameter names, and file suffix. The fine variant also normalises",
        "digit runs and long alphanumeric tokens in path segments.",
        "",
        "| Template | Validation rows with a template seen in train | Benign validation rows |",
        "|---|---|---|",
        f"| Coarse | {summary['template_coverage']['coarse_seen_share_validation']:.1%} | "
        f"{summary['template_coverage']['coarse_seen_share_validation_benign']:.1%} |",
        f"| Fine | {summary['template_coverage']['fine_seen_share_validation']:.1%} | "
        f"{summary['template_coverage']['fine_seen_share_validation_benign']:.1%} |",
        "",
        "## Model behaviour on seen vs unseen templates (validation)",
        "",
        "| Template | Class | Seen in train | Unseen in train |",
        "|---|---|---|---|",
    ]
    for name in ("coarse", "fine"):
        for label_name in ("legitimate", "phishing"):
            lines.append(
                f"| {name} | {label_name} | "
                f"{fmt(seen_metrics[f'{name}_{label_name}_seen'])} | "
                f"{fmt(seen_metrics[f'{name}_{label_name}_unseen'])} |"
            )
    lines += [
        "",
        "For legitimate rows the error rate is the false-positive rate; for phishing rows",
        "it is the false-negative rate. A much higher error rate on unseen templates would",
        "indicate that the model relies on generator-specific shapes.",
        "",
        "## Tokens most concentrated in the generated benign class",
        "",
        "| Token | Benign rows | Phishing rows | Benign share |",
        "|---|---|---|---|",
    ]
    for row in benign_only:
        lines.append(
            f"| `{row['token']}` | {row['benign_rows']:,} | {row['phishing_rows']:,} | "
            f"{row['benign_share']:.1%} |"
        )
    lines += [
        "",
        "These tokens are not model inputs directly; they can still influence aggregate",
        "features such as path length, query length, and entropy. They are listed so the",
        "generator's vocabulary is visible rather than hidden.",
        "",
        "## Conclusion",
        "",
        "Exact-URL and registrable-domain leakage are zero by construction. Template",
        "coverage and the seen/unseen error comparison show how much of the validation",
        "result could be explained by repeated synthetic shapes. The independent sanity",
        "set remains the template-independent check.",
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    printed = ("exact_overlap", "group_overlap", "conflicting_groups", "template_coverage")
    print(json.dumps({key: summary[key] for key in printed}, indent=2))
    print(f"wrote {args.report} and {args.json}")


if __name__ == "__main__":
    main()
