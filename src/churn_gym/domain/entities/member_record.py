# src/churn_gym/domain/entities/member_record.py
from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class MemberRecord:
    member_id: str
    age: Optional[float]
    gender: Optional[str]
    membership_type: Optional[str]
    join_date: Optional[date]
    last_visit_date: Optional[date]
    favorite_exercise: Optional[str]
    avg_workout_duration_min: Optional[float]
    avg_calories_burned: Optional[float]
    total_weight_lifted_kg: Optional[float]
    visits_per_month: Optional[float]
    churn: Optional[bool]  # None at inference time

    # Number of core fields that were missing on the raw record, captured by
    # RobustPreprocessingPipeline *before* any imputation — see
    # infrastructure/ml/preprocessing/robust_preprocessing_pipeline.py.
    missing_field_count: Optional[int] = None
