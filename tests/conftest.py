"""Shared fixtures for the whole test suite."""
from datetime import date
from typing import List, Optional

import numpy as np
import pytest
from churn_gym.domain.entities.raw_member_record import RawMemberRecord


def make_raw_record(member_id: str, churn: Optional[str], **overrides) -> RawMemberRecord:
    """Builds a RawMemberRecord with sensible defaults, overridable per-field."""
    defaults = dict(
        member_id=member_id,
        name=f"Member {member_id}",
        age=30.0,
        gender="Male",
        address=None,
        phone_number=None,
        membership_type="Monthly",
        join_date=date(2023, 1, 1),
        last_visit_date=date(2026, 1, 1),
        favorite_exercise="Squats",
        avg_workout_duration_min=60.0,
        avg_calories_burned=500.0,
        total_weight_lifted_kg=5000.0,
        visits_per_month=10.0,
        churn=churn,
    )
    defaults.update(overrides)
    return RawMemberRecord(**defaults)


@pytest.fixture
def raw_records() -> List[RawMemberRecord]:
    """
    40 synthetic records with a genuine, learnable churn signal
    (few monthly visits -> churn) and ~10% missing `age`/`visits_per_month` —
    deterministic (fixed seed), fast, and realistic enough to exercise
    imputation, splitting, and a tiny real CatBoost fit without needing the
    real project CSVs.
    """
    rng = np.random.default_rng(42)
    records = []
    for i in range(40):
        low_engagement = i % 3 == 0
        visits = float(rng.uniform(1, 6)) if low_engagement else float(rng.uniform(15, 28))
        churn = "Yes" if low_engagement else "No"
        age = None if i % 8 == 0 else float(rng.integers(18, 60))
        visits_value = None if i % 13 == 0 else visits
        records.append(
            make_raw_record(
                str(i),
                churn,
                age=age,
                visits_per_month=visits_value,
                gender="Female" if i % 2 else "Male",
                membership_type=["Monthly", "Quarterly", "Yearly"][i % 3],
            )
        )
    return records
