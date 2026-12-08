import pytest

from phishing_url_detector.data import DatasetRow
from phishing_url_detector.splitting import SplitConfig, split_rows


def build_rows(group_count: int = 40) -> list[DatasetRow]:
    rows: list[DatasetRow] = []
    for index in range(group_count):
        group = f"group{index}.example"
        for offset in range(2):
            rows.append(DatasetRow(f"https://{group}/legit{offset}", 0, group))
            rows.append(DatasetRow(f"https://{group}/phish{offset}", 1, group))
    for index in range(5):
        rows.append(DatasetRow(f"https://tenant.weeblysite.com/{index}", 1, "weeblysite.com"))
    return rows


def test_split_keeps_groups_whole_and_special_group_in_train() -> None:
    split = split_rows(build_rows(), SplitConfig())

    assert split.group_overlap == 0
    assert split.special_group_rows == 5
    assert all(row.group != "weeblysite.com" for row in split.validation + split.test)
    assert any(row.group == "weeblysite.com" for row in split.train)
    assert len(split.train) + len(split.validation) + len(split.test) == 165


def test_split_class_counts_and_ratios() -> None:
    split = split_rows(build_rows(), SplitConfig())

    assert split.class_counts["train"] == {"legitimate": 56, "phishing": 61}
    assert split.class_counts["validation"] == {"legitimate": 12, "phishing": 12}
    assert split.class_counts["test"] == {"legitimate": 12, "phishing": 12}
    assert split.class_ratios["validation"] == 0.5
    assert split.class_ratios["test"] == 0.5
    assert len(split.fold_sizes) == 20


def test_missing_special_group_is_allowed() -> None:
    rows = [row for row in build_rows() if row.group != "weeblysite.com"]
    split = split_rows(rows, SplitConfig())

    assert split.special_group_rows == 0
    assert split.group_overlap == 0


def test_invalid_fold_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        SplitConfig(train_folds=14, validation_folds=3, test_folds=2)


def test_special_group_cannot_target_test() -> None:
    with pytest.raises(ValueError):
        SplitConfig(special_group_partition="test")
