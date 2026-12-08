"""Evaluate the final artifact on the hand-written sanity set.

The sanity set is never used for model, threshold, or band selection. It is a
separate honest check of how the dataset-trained model behaves on ordinary
URLs, and its result is reported apart from the held-out test metrics.

The fixture has two origins: the original 40 URLs (whose outcomes were seen
before the expansion) and the 125 URLs added afterwards. The expanded subset is
reported separately so the reader can discount the original, already-observed
subset.
"""

from __future__ import annotations

import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from typing import Any

from phishing_url_detector.artifact import load_any_model

COLUMNS = ("url", "label", "category", "origin")
ORIGINS = {"original", "expanded"}
Z_95 = 1.959963984540054


def load_fixture(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Sanity fixture columns must be url,label,category,origin")
        rows = [dict(row) for row in reader]
    # The checked-in fixture is defanged to prevent accidental clicks in public
    # repository viewers. Restore only the scheme in memory; never fetch a URL.
    for row in rows:
        row["url"] = _refang_url(row["url"])
    if not 150 <= len(rows) <= 500:
        raise ValueError("Sanity fixture must contain 150 to 500 URLs")
    if len({row["url"] for row in rows}) != len(rows):
        raise ValueError("Sanity fixture URLs must be unique")
    if {row["label"] for row in rows} != {"0", "1"}:
        raise ValueError("Sanity fixture must contain both classes")
    if {row["origin"] for row in rows} != ORIGINS:
        raise ValueError("Sanity fixture must contain both original and expanded rows")
    if any(not row["category"].strip() for row in rows):
        raise ValueError("Sanity fixture categories must be non-empty")
    return rows


def _refang_url(url: str) -> str:
    lowered = url.lower()
    if lowered.startswith("hxxps://"):
        return "https://" + url[len("hxxps://") :]
    if lowered.startswith("hxxp://"):
        return "http://" + url[len("hxxp://") :]
    return url


def _defang_url(url: str) -> str:
    lowered = url.lower()
    if lowered.startswith("https://"):
        return "hxxps://" + url[len("https://") :]
    if lowered.startswith("http://"):
        return "hxxp://" + url[len("http://") :]
    return url


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    low, high = wilson_interval(correct, total)
    return {
        "rows": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "ci_low": low,
        "ci_high": high,
    }


def _format_interval(stats: dict[str, Any]) -> str:
    return f"{stats['accuracy']:.1%} ({stats['ci_low']:.1%}–{stats['ci_high']:.1%})"


def evaluate(
    artifact: Path,
    fixture: Path,
    report: Path,
    json_report: Path | None = None,
) -> dict[str, object]:
    model = load_any_model(artifact)
    rows = load_fixture(fixture)

    results = []
    for row in rows:
        prediction = model.predict(row["url"])
        actual = "phishing" if row["label"] == "1" else "legitimate"
        results.append(
            {
                **row,
                "actual": actual,
                "predicted": prediction["prediction"],
                "score": prediction["model_score"],
                "band": prediction["band"],
                "correct": prediction["prediction"] == actual,
            }
        )

    overall = _group_stats(results)
    by_origin = {
        origin: _group_stats([row for row in results if row["origin"] == origin])
        for origin in sorted(ORIGINS)
    }
    by_actual = {
        name: _group_stats([row for row in results if row["actual"] == name])
        for name in ("legitimate", "phishing")
    }
    constant_legitimate = by_actual["legitimate"]["rows"] / overall["rows"]
    constant_phishing = by_actual["phishing"]["rows"] / overall["rows"]
    balanced_accuracy = (
        by_actual["legitimate"]["accuracy"] + by_actual["phishing"]["accuracy"]
    ) / 2.0
    categories: dict[str, dict[str, Any]] = {}
    for item in results:
        categories.setdefault(item["category"], []).append(item)
    category_stats = {name: _group_stats(group) for name, group in categories.items()}

    lines = [
        "# Independent sanity set",
        "",
        "Hand-written URL strings, never fetched or visited. This set was not used for",
        "training, threshold selection, band selection, or model choice. It is reported",
        "separately from the held-out test metrics.",
        "",
        f"- Artifact: `{artifact}`",
        f"- Model version: `{model.version}`",
        f"- Binary threshold: `{model.threshold}`",
        f"- Bands: likely legitimate < `{model.low}`, "
        f"suspicious < `{model.high}`, likely phishing otherwise",
        f"- Rows: {overall['rows']}",
        f"- Correct: {overall['correct']} ({overall['accuracy']:.1%})",
        f"- 95% confidence interval (Wilson): {_format_interval(overall)}",
        f"- Constant-legitimate baseline: {constant_legitimate:.1%} "
        f"({by_actual['legitimate']['rows']} of {overall['rows']} rows are legitimate)",
        f"- Constant-phishing baseline: {constant_phishing:.1%}",
        f"- Balanced accuracy (mean of the two class accuracies): {balanced_accuracy:.1%}",
        "",
        "The suspicious band is a narrow transition window around the binary threshold,",
        "not a third verdict. The result page states this explicitly; see",
        "`docs/02-model-baseline.md` for the band support on validation and test.",
        "",
        "The original 40 URLs were written and scored before this expansion. Their",
        "outcomes were therefore already known when the 125 additional URLs were",
        "written. The `expanded` subset is the cleaner prospective estimate; the",
        "original subset is shown for continuity and is not presented as unseen.",
        "",
        "## By origin",
        "",
        "| Origin | Rows | Correct | Accuracy (95% CI) |",
        "|---|---|---|---|",
    ]
    for origin in sorted(by_origin):
        stats = by_origin[origin]
        lines.append(
            f"| {origin} | {stats['rows']} | {stats['correct']} | {_format_interval(stats)} |"
        )
    lines += [
        "",
        "## By actual class",
        "",
        "| Actual | Rows | Correct | Accuracy (95% CI) |",
        "|---|---|---|---|",
    ]
    for name in ("legitimate", "phishing"):
        stats = by_actual[name]
        lines.append(
            f"| {name} | {stats['rows']} | {stats['correct']} | {_format_interval(stats)} |"
        )
    lines += [
        "",
        "## Per category",
        "",
        "| Category | Rows | Correct | Accuracy (95% CI) |",
        "|---|---|---|---|",
    ]
    for name in sorted(category_stats):
        stats = category_stats[name]
        lines.append(
            f"| {name} | {stats['rows']} | {stats['correct']} | {_format_interval(stats)} |"
        )
    lines += [
        "",
        "## Per URL",
        "",
        "| Actual | Predicted | Score | Band | Correct | Origin | Category | URL |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        mark = "yes" if item["correct"] else "**no**"
        lines.append(
            f"| {item['actual']} | {item['predicted']} | {item['score']:.6f} | "
            f"{item['band']} | {mark} | {item['origin']} | {item['category']} | "
            f"`{_defang_url(item['url'])}` |"
        )
    lines += [
        "",
        "## Misclassifications",
        "",
    ]
    misses = [item for item in results if not item["correct"]]
    if not misses:
        lines.append("None.")
    else:
        for item in misses:
            lines.append(
                f"- {item['actual']} labelled as **{item['predicted']}** "
                f"(score {item['score']:.6f}, {item['band']}, {item['origin']}, "
                f"{item['category']}): `{_defang_url(item['url'])}`"
            )
    lines += [
        "",
        "## Notes",
        "",
        "- The score is the Random Forest's fraction of positive votes. It is not a",
        "  calibrated real-world probability.",
        "- The labels for constructed phishing-style URLs describe the pattern the URL",
        "  was written to imitate; no URL was visited or verified as malicious.",
        "- Categories are deliberately unbalanced because they describe hand-written",
        "  scenarios, not the dataset's class prior. Overall accuracy is therefore not",
        "  an estimate of real-world base-rate performance.",
        "",
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    summary: dict[str, object] = {
        "rows": overall["rows"],
        "correct": overall["correct"],
        "accuracy": round(overall["accuracy"], 6),
        "ci_low": round(overall["ci_low"], 6),
        "ci_high": round(overall["ci_high"], 6),
        "constant_legitimate": round(constant_legitimate, 6),
        "constant_phishing": round(constant_phishing, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "misclassifications": len(misses),
        "by_origin": by_origin,
        "by_actual": by_actual,
        "categories": category_stats,
    }
    if json_report is not None:
        json_report.parent.mkdir(parents=True, exist_ok=True)
        json_report.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/model.json"))
    parser.add_argument("--fixture", type=Path, default=Path("tests/fixtures/sanity_urls.csv"))
    parser.add_argument("--report", type=Path, default=Path("docs/02-sanity-set.md"))
    parser.add_argument("--json-report", type=Path, default=Path("docs/02-sanity-set.json"))
    args = parser.parse_args()
    summary = evaluate(args.model, args.fixture, args.report, args.json_report)
    print(
        f"rows={summary['rows']} correct={summary['correct']} "
        f"accuracy={summary['accuracy']} "
        f"ci95={summary['ci_low']}-{summary['ci_high']} "
        f"misses={summary['misclassifications']}"
    )
    for origin, stats in summary["by_origin"].items():
        print(
            f"{origin}: {stats['correct']}/{stats['rows']} "
            f"({stats['accuracy']:.3f}, {stats['ci_low']:.3f}-{stats['ci_high']:.3f})"
        )
    for name, stats in summary["categories"].items():
        print(f"{name}: {stats['correct']}/{stats['rows']}")


if __name__ == "__main__":
    main()
