import pytest
from churn_gym.infrastructure.ml.preprocessing.dataset_splitter import DatasetSplitter


def _churn_rate(records) -> float:
    yes = sum(1 for r in records if str(r.churn).strip().lower() == "yes")
    return yes / len(records)


def test_split_sizes_match_configured_ratios(raw_records):
    split = DatasetSplitter(train_size=0.6, calibration_size=0.2, test_size=0.2, random_state=42).split(raw_records)

    assert len(split.train) + len(split.calibration) + len(split.test) == len(raw_records)
    # exact counts on 40 records: 24 / 8 / 8
    assert len(split.train) == 24
    assert len(split.calibration) == 8
    assert len(split.test) == 8


def test_two_way_split_leaves_calibration_empty(raw_records):
    split = DatasetSplitter(train_size=0.7, calibration_size=0.0, test_size=0.3, random_state=42).split(raw_records)

    assert split.calibration == []
    assert len(split.train) + len(split.test) == len(raw_records)


def test_stratification_preserves_churn_rate(raw_records):
    split = DatasetSplitter(
        train_size=0.6, calibration_size=0.2, test_size=0.2, random_state=42, stratify=True
    ).split(raw_records)

    full_rate = _churn_rate(raw_records)
    for records in (split.train, split.calibration, split.test):
        assert abs(_churn_rate(records) - full_rate) < 0.15  # small sample, allow some slack


def test_same_seed_is_deterministic(raw_records):
    splitter = DatasetSplitter(train_size=0.6, calibration_size=0.2, test_size=0.2, random_state=7)
    first = splitter.split(raw_records)
    second = splitter.split(raw_records)

    assert [r.member_id for r in first.train] == [r.member_id for r in second.train]
    assert [r.member_id for r in first.test] == [r.member_id for r in second.test]


def test_no_record_appears_in_two_splits(raw_records):
    split = DatasetSplitter(train_size=0.6, calibration_size=0.2, test_size=0.2, random_state=42).split(raw_records)

    train_ids = {r.member_id for r in split.train}
    calibration_ids = {r.member_id for r in split.calibration}
    test_ids = {r.member_id for r in split.test}

    assert train_ids.isdisjoint(calibration_ids)
    assert train_ids.isdisjoint(test_ids)
    assert calibration_ids.isdisjoint(test_ids)


def test_invalid_ratios_raise_value_error():
    with pytest.raises(ValueError):
        DatasetSplitter(train_size=0.5, calibration_size=0.3, test_size=0.3)
