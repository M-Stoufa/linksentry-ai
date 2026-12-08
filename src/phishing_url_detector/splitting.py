"""Registrable-domain, class-stratified train/validation/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from phishing_url_detector.data import DatasetRow


@dataclass(frozen=True)
class SplitConfig:
    seed: int = 42
    n_folds: int = 20
    train_folds: int = 14
    validation_folds: int = 3
    test_folds: int = 3
    special_group: str = "weeblysite.com"
    special_group_partition: str = "train"

    def __post_init__(self) -> None:
        if self.n_folds < 3:
            raise ValueError("n_folds must be at least 3")
        if self.train_folds + self.validation_folds + self.test_folds != self.n_folds:
            raise ValueError("Fold counts must add up to n_folds")
        if min(self.train_folds, self.validation_folds, self.test_folds) < 1:
            raise ValueError("Every partition needs at least one fold")
        if self.special_group_partition != "train":
            raise ValueError("The special group can only be assigned to train")


@dataclass(frozen=True)
class DatasetSplit:
    train: list[DatasetRow]
    validation: list[DatasetRow]
    test: list[DatasetRow]
    class_counts: dict[str, dict[str, int]]
    class_ratios: dict[str, float]
    group_counts: dict[str, int]
    group_overlap: int
    special_group_rows: int
    fold_sizes: list[int]

    def summary(self) -> dict[str, Any]:
        return {
            "rows": {
                "train": len(self.train),
                "validation": len(self.validation),
                "test": len(self.test),
            },
            "class_counts": self.class_counts,
            "class_ratios": self.class_ratios,
            "group_counts": self.group_counts,
            "group_overlap": self.group_overlap,
            "special_group_rows": self.special_group_rows,
            "fold_sizes": self.fold_sizes,
        }


def _class_counts(rows: list[DatasetRow]) -> dict[str, int]:
    return {
        "legitimate": sum(1 for row in rows if row.label == 0),
        "phishing": sum(1 for row in rows if row.label == 1),
    }


def _phishing_ratio(rows: list[DatasetRow]) -> float:
    return round(sum(1 for row in rows if row.label == 1) / len(rows), 6) if rows else 0.0


def split_rows(rows: list[DatasetRow], config: SplitConfig) -> DatasetSplit:
    if not rows:
        raise ValueError("At least one row is required")

    special = [row for row in rows if row.group == config.special_group]
    rest = [row for row in rows if row.group != config.special_group]
    if len(rest) < config.n_folds:
        raise ValueError("Not enough rows for the requested fold count")

    labels = np.asarray([row.label for row in rest])
    groups = np.asarray([row.group for row in rest])
    for label in (0, 1):
        class_groups = np.unique(groups[labels == label])
        if len(class_groups) < config.n_folds:
            raise ValueError(
                f"Class {label} has {len(class_groups)} groups; "
                f"at least {config.n_folds} are needed for stratified folds"
            )

    splitter = StratifiedGroupKFold(
        n_splits=config.n_folds,
        shuffle=True,
        random_state=config.seed,
    )
    dummy = np.zeros((len(rest), 1))
    folds = [test_index for _, test_index in splitter.split(dummy, labels, groups)]

    train_end = config.train_folds
    validation_end = train_end + config.validation_folds
    train_index = np.concatenate(folds[:train_end])
    validation_index = np.concatenate(folds[train_end:validation_end])
    test_index = np.concatenate(folds[validation_end:])

    train = [rest[int(index)] for index in train_index]
    validation = [rest[int(index)] for index in validation_index]
    test = [rest[int(index)] for index in test_index]
    train.extend(special)

    train_groups = {row.group for row in train}
    validation_groups = {row.group for row in validation}
    test_groups = {row.group for row in test}
    overlap = (
        len(train_groups & validation_groups)
        + len(train_groups & test_groups)
        + len(validation_groups & test_groups)
    )
    if overlap:
        raise ValueError("Group leakage detected between partitions")
    if special and any(row.group != config.special_group for row in special):
        raise ValueError("Special group filter failed")
    if any(row.group == config.special_group for row in validation + test):
        raise ValueError("Special group leaked outside train")

    partitions = {"train": train, "validation": validation, "test": test}
    return DatasetSplit(
        train=train,
        validation=validation,
        test=test,
        class_counts={name: _class_counts(part) for name, part in partitions.items()},
        class_ratios={name: _phishing_ratio(part) for name, part in partitions.items()},
        group_counts={
            "train": len(train_groups),
            "validation": len(validation_groups),
            "test": len(test_groups),
        },
        group_overlap=overlap,
        special_group_rows=len(special),
        fold_sizes=[len(fold) for fold in folds],
    )
