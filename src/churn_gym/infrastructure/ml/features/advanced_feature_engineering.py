from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Iterable, List, Optional

from churn_gym.domain.entities.feature_vector import FeatureVector
from churn_gym.domain.entities.member_record import MemberRecord
from churn_gym.domain.interfaces.feature_engineering_pipeline import FeatureEngineeringPipeline


class AdvancedFeatureEngineeringPipeline(FeatureEngineeringPipeline):
    """Create explainable gym-engagement features without using the target.

    ``reference_date`` is the observation date at which churn risk is scored.
    Supplying it is important for historical datasets: using today's date for
    old visits would create artificial temporal drift.
    """

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self.reference_date = reference_date

    def run(self, records: Iterable[MemberRecord]) -> List[FeatureVector]:
        records = list(records)
        observation_date = self.reference_date or date.today()
        return [self._build(record, observation_date) for record in records]

    def _build(self, record: MemberRecord, observation_date: date) -> FeatureVector:
        age = self._number(record.age)
        duration = self._number(record.avg_workout_duration_min)
        calories = self._number(record.avg_calories_burned)
        weight = self._number(record.total_weight_lifted_kg)
        visits = self._number(record.visits_per_month)

        active_span_days = self._days_between(record.join_date, record.last_visit_date)
        membership_age_days = self._days_between(record.join_date, observation_date)
        days_since_last_visit = self._days_between(record.last_visit_date, observation_date)

        expected_visit_interval_days = self._safe_divide(30.0, visits)
        recency_frequency_score = self._safe_divide(days_since_last_visit, expected_visit_interval_days)
        inactivity_ratio = self._safe_divide(days_since_last_visit, membership_age_days)

        # Prefer the count captured by the preprocessing pipeline *before* any
        # imputation (RobustPreprocessingPipeline sets it) — once a pipeline
        # imputes missing values, re-deriving "missingness" from the now-filled
        # record fields below would always read as zero. Fall back to the old
        # None-counting logic for pipelines that don't set it (e.g. Basic).
        if record.missing_field_count is not None:
            missing_profile_count = float(record.missing_field_count)
        else:
            missing_profile_count = float(
                sum(value is None for value in (age, duration, calories, weight, visits, record.join_date))
            )

        return FeatureVector(
            member_id=str(record.member_id),
            age=age,
            avg_workout_duration_min=duration,
            avg_calories_burned=calories,
            total_weight_lifted_kg=weight,
            visits_per_month=visits,
            gender=self._category(record.gender),
            membership_type=self._category(record.membership_type),
            favorite_exercise=self._category(record.favorite_exercise),
            tenure_days=active_span_days,
            days_since_last_visit=days_since_last_visit,
            membership_age_days=membership_age_days,
            tenure_bucket=self._tenure_bucket(membership_age_days),
            visit_recency_bucket=self._recency_bucket(days_since_last_visit),
            age_group=self._age_group(age),
            visit_frequency_bucket=self._frequency_bucket(visits),
            calories_per_minute=self._safe_divide(calories, duration),
            weight_per_visit=self._safe_divide(weight, visits),
            attendance_rate=self._safe_divide(visits, 30.0),
            recency_frequency_score=recency_frequency_score,
            weight_intensity=self._safe_divide(weight, duration),
            inactivity_ratio=inactivity_ratio,
            expected_visit_interval_days=expected_visit_interval_days,
            monthly_training_minutes=self._product(visits, duration),
            monthly_calorie_load=self._product(visits, calories),
            membership_commitment_months=self._commitment_months(record.membership_type),
            missing_profile_count=missing_profile_count,
            churn=int(record.churn) if record.churn is not None and self._number(record.churn) is not None else 0,
        )

    @staticmethod
    def _number(value) -> Optional[float]:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if isfinite(number) else None

    @staticmethod
    def _safe_divide(numerator, denominator) -> Optional[float]:
        if numerator is None or denominator is None or denominator <= 0:
            return None
        return float(numerator / denominator)

    @staticmethod
    def _product(left, right) -> Optional[float]:
        return float(left * right) if left is not None and right is not None else None

    @staticmethod
    def _days_between(start: Optional[date], end: Optional[date]) -> Optional[int]:
        if start is None or end is None:
            return None
        return max((end - start).days, 0)

    @staticmethod
    def _category(value) -> str:
        return str(value).strip().lower() if value else "unknown"

    @staticmethod
    def _age_group(age: Optional[float]) -> str:
        if age is None:
            return "unknown"
        if age < 25:
            return "under_25"
        if age < 40:
            return "25_39"
        if age < 55:
            return "40_54"
        return "55_plus"

    @staticmethod
    def _frequency_bucket(visits: Optional[float]) -> str:
        if visits is None:
            return "unknown"
        if visits < 4:
            return "very_low"
        if visits < 8:
            return "low"
        if visits < 16:
            return "regular"
        return "high"

    @staticmethod
    def _tenure_bucket(days: Optional[int]) -> str:
        if days is None:
            return "unknown"
        if days < 90:
            return "onboarding"
        if days < 365:
            return "established"
        return "loyal"

    @staticmethod
    def _recency_bucket(days: Optional[int]) -> str:
        if days is None:
            return "unknown"
        if days < 7:
            return "active_this_week"
        if days < 30:
            return "active_this_month"
        if days < 90:
            return "at_risk"
        return "dormant"

    @staticmethod
    def _commitment_months(membership_type) -> Optional[float]:
        normalized = str(membership_type).strip().lower() if membership_type else ""
        return {"monthly": 1.0, "quarterly": 3.0, "yearly": 12.0, "annual": 12.0}.get(normalized)
