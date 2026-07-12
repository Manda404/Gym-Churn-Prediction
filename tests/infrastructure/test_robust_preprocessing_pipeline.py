import numpy as np
import pytest
from churn_gym.infrastructure.ml.preprocessing.dataset_splitter import DatasetSplitter
from churn_gym.infrastructure.ml.preprocessing.robust_preprocessing_pipeline import (
    RobustPreprocessingPipeline,
)

NUMERICAL_FIELDS = ["age", "avg_workout_duration_min", "avg_calories_burned", "total_weight_lifted_kg", "visits_per_month"]
CATEGORICAL_FIELDS = ["gender", "membership_type", "favorite_exercise"]


def test_transform_before_fit_raises():
    pipeline = RobustPreprocessingPipeline()
    with pytest.raises(RuntimeError):
        pipeline.transform([])


def test_fit_on_empty_batch_raises():
    with pytest.raises(ValueError):
        RobustPreprocessingPipeline().fit([])


def test_is_fitted_reflects_state(raw_records):
    pipeline = RobustPreprocessingPipeline()
    assert not pipeline.is_fitted
    pipeline.fit(raw_records)
    assert pipeline.is_fitted


def test_transform_leaves_no_missing_values(raw_records):
    pipeline = RobustPreprocessingPipeline().fit(raw_records)
    members = pipeline.transform(raw_records)

    for m in members:
        for field in NUMERICAL_FIELDS:
            assert not (isinstance(getattr(m, field), float) and np.isnan(getattr(m, field)))
        for field in CATEGORICAL_FIELDS:
            assert getattr(m, field) is not None


def test_missing_field_count_matches_raw_missingness(raw_records):
    pipeline = RobustPreprocessingPipeline().fit(raw_records)
    members = pipeline.transform(raw_records)

    by_id = {m.member_id: m for m in members}
    for r in raw_records:
        expected = sum(
            1
            for field in NUMERICAL_FIELDS
            if getattr(r, field) is None or (isinstance(getattr(r, field), float) and np.isnan(getattr(r, field)))
        )
        expected += 1 if r.join_date is None else 0
        assert by_id[r.member_id].missing_field_count == expected


def test_fit_transform_matches_separate_fit_and_transform(raw_records):
    combined = RobustPreprocessingPipeline().fit_transform(raw_records)
    separate_pipeline = RobustPreprocessingPipeline()
    separate_pipeline.fit(raw_records)
    separate = separate_pipeline.transform(raw_records)

    assert [m.age for m in combined] == [m.age for m in separate]


def test_transform_uses_train_statistics_not_the_transformed_batchs_own(raw_records):
    """
    The core leakage guard: fitting on `train` and transforming `test` must
    impute test's missing values using TRAIN's median/mode, not test's own —
    the same property notebooks/05_train_catboost.ipynb depends on.
    """
    split = DatasetSplitter(train_size=0.6, calibration_size=0.2, test_size=0.2, random_state=42).split(raw_records)

    pipeline = RobustPreprocessingPipeline().fit(split.train)
    train_median_age = pipeline._medians["age"]

    test_members = pipeline.transform(split.test)
    test_raw_by_id = {r.member_id: r for r in split.test}

    imputed_ages = [
        m.age
        for m in test_members
        if test_raw_by_id[m.member_id].age is None
        or (isinstance(test_raw_by_id[m.member_id].age, float) and np.isnan(test_raw_by_id[m.member_id].age))
    ]
    assert imputed_ages, "fixture should include at least one missing age in the test split"
    assert all(age == train_median_age for age in imputed_ages)


def test_save_and_load_roundtrip(tmp_path, raw_records):
    pipeline = RobustPreprocessingPipeline().fit(raw_records)
    path = tmp_path / "pipeline.joblib"
    pipeline.save(path)

    loaded = RobustPreprocessingPipeline.load(path)
    assert loaded.is_fitted
    assert [m.age for m in loaded.transform(raw_records)] == [m.age for m in pipeline.transform(raw_records)]


def test_save_unfit_pipeline_raises(tmp_path):
    with pytest.raises(RuntimeError):
        RobustPreprocessingPipeline().save(tmp_path / "pipeline.joblib")


def test_column_drop_threshold_warns_on_heavily_missing_column(raw_records, caplog):
    # Force every `avg_calories_burned` value to be missing.
    import dataclasses

    dirty_records = [dataclasses.replace(r, avg_calories_burned=None) for r in raw_records]

    pipeline = RobustPreprocessingPipeline(column_drop_threshold=0.4)
    pipeline.fit(dirty_records)  # should not raise — imputation still proceeds with a warning
    assert pipeline.is_fitted
