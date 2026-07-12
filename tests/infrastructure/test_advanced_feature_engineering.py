from datetime import date

import pytest
from churn_gym.domain.entities.member_record import MemberRecord
from churn_gym.infrastructure.ml.features.advanced_feature_engineering import (
    AdvancedFeatureEngineeringPipeline,
)

REFERENCE_DATE = date(2026, 1, 1)


def make_member(**overrides) -> MemberRecord:
    defaults = dict(
        member_id="1",
        age=30.0,
        gender="Male",
        membership_type="Monthly",
        join_date=date(2025, 1, 1),
        last_visit_date=date(2025, 12, 1),
        favorite_exercise="Squats",
        avg_workout_duration_min=60.0,
        avg_calories_burned=500.0,
        total_weight_lifted_kg=5000.0,
        visits_per_month=10.0,
        churn=0,
        missing_field_count=0,
    )
    defaults.update(overrides)
    return MemberRecord(**defaults)


@pytest.fixture
def pipeline() -> AdvancedFeatureEngineeringPipeline:
    return AdvancedFeatureEngineeringPipeline(reference_date=REFERENCE_DATE)


def test_reference_date_drives_deterministic_day_counts(pipeline):
    member = make_member(join_date=date(2025, 1, 1), last_visit_date=date(2025, 12, 1))
    (vector,) = pipeline.run([member])

    assert vector.membership_age_days == (REFERENCE_DATE - date(2025, 1, 1)).days
    assert vector.days_since_last_visit == (REFERENCE_DATE - date(2025, 12, 1)).days
    assert vector.tenure_days == (date(2025, 12, 1) - date(2025, 1, 1)).days


def test_missing_dates_produce_none_not_a_crash(pipeline):
    member = make_member(join_date=None, last_visit_date=None)
    (vector,) = pipeline.run([member])

    assert vector.membership_age_days is None
    assert vector.days_since_last_visit is None
    assert vector.tenure_bucket == "unknown"
    assert vector.visit_recency_bucket == "unknown"


def test_missing_field_count_passes_through_unchanged(pipeline):
    member = make_member(missing_field_count=3)
    (vector,) = pipeline.run([member])
    assert vector.missing_profile_count == 3.0


@pytest.mark.parametrize(
    "age, expected_bucket",
    [(18, "under_25"), (24.9, "under_25"), (25, "25_39"), (39.9, "25_39"), (40, "40_54"), (54.9, "40_54"), (55, "55_plus"), (None, "unknown")],
)
def test_age_group_boundaries(pipeline, age, expected_bucket):
    (vector,) = pipeline.run([make_member(age=age)])
    assert vector.age_group == expected_bucket


@pytest.mark.parametrize(
    "visits, expected_bucket",
    [(1, "very_low"), (3.9, "very_low"), (4, "low"), (7.9, "low"), (8, "regular"), (15.9, "regular"), (16, "high"), (None, "unknown")],
)
def test_visit_frequency_bucket_boundaries(pipeline, visits, expected_bucket):
    (vector,) = pipeline.run([make_member(visits_per_month=visits)])
    assert vector.visit_frequency_bucket == expected_bucket


@pytest.mark.parametrize(
    "membership_type, expected_months",
    [("Monthly", 1.0), ("Quarterly", 3.0), ("Yearly", 12.0), ("Annual", 12.0), ("Weekly", None), (None, None)],
)
def test_membership_commitment_months(pipeline, membership_type, expected_months):
    (vector,) = pipeline.run([make_member(membership_type=membership_type)])
    assert vector.membership_commitment_months == expected_months


def test_zero_visits_does_not_raise_division_error(pipeline):
    member = make_member(visits_per_month=0.0)
    (vector,) = pipeline.run([member])
    # _safe_divide treats denominator <= 0 as "undefined", not a crash.
    assert vector.expected_visit_interval_days is None
    assert vector.weight_per_visit is None


def test_churn_none_defaults_to_zero(pipeline):
    (vector,) = pipeline.run([make_member(churn=None)])
    assert vector.churn == 0
