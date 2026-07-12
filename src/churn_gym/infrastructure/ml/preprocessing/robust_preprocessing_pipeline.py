from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import joblib
import numpy as np

from churn_gym.domain.entities.member_record import MemberRecord
from churn_gym.domain.entities.raw_member_record import RawMemberRecord
from churn_gym.domain.interfaces.preprocessing_pipeline import PreprocessingPipeline
from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger

NUMERICAL_RAW_FIELDS = [
    "age",
    "avg_workout_duration_min",
    "avg_calories_burned",
    "total_weight_lifted_kg",
    "visits_per_month",
]
CATEGORICAL_RAW_FIELDS = ["gender", "membership_type", "favorite_exercise"]


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except TypeError:
        return False


class RobustPreprocessingPipeline(PreprocessingPipeline):
    """
    fit/transform preprocessing pipeline:

    - `fit(train_raw_records)` computes and stores the per-column median
      (numerical fields) / mode (categorical fields) from the given batch —
      call this on the TRAIN split only.
    - `transform(raw_records)` imputes missing numerical/categorical values
      using the statistics learned by `fit()`, so calibration/test rows (or
      a live inference request) never influence their own imputed values.
    - `fit_transform(raw_records)` is a convenience for the common
      "fit and immediately transform this same batch" case (e.g. a quick
      exploratory pass with no split yet) — inherited from the interface.

    Also warns (via logger) about any column whose missing rate on the fit
    batch exceeds `column_drop_threshold` — a signal that imputation alone
    may not be trustworthy and the column should be reviewed before
    training. On the current dataset nothing crosses the default 40%
    threshold; this is a safety net for future/dirtier data.

    Dates (`join_date`, `last_visit_date`) are intentionally left untouched —
    imputing a date is a different problem than imputing a scalar, and
    `AdvancedFeatureEngineeringPipeline` already has explicit handling for a
    missing `join_date`.

    `MemberRecord.missing_field_count` preserves how many of the 6 core
    fields (5 numerics + `join_date`) were missing on the *raw* record,
    captured before imputation — this is what feeds
    `FeatureVector.missing_profile_count` downstream, so imputing values here
    doesn't erase that signal.
    """

    def __init__(self, column_drop_threshold: float = 0.4):
        self.column_drop_threshold = column_drop_threshold
        self.logger = LoguruLogger()
        self._medians: Optional[Dict[str, float]] = None
        self._modes: Optional[Dict[str, str]] = None

    @property
    def is_fitted(self) -> bool:
        return self._medians is not None and self._modes is not None

    def fit(self, raw_records: Iterable[RawMemberRecord]) -> "RobustPreprocessingPipeline":
        raw_records = list(raw_records)
        n = len(raw_records)
        if n == 0:
            raise ValueError("Cannot fit RobustPreprocessingPipeline on zero records.")

        self._warn_on_high_missing_rate(raw_records, n)
        self._medians = {field: self._median(raw_records, field) for field in NUMERICAL_RAW_FIELDS}
        self._modes = {field: self._mode(raw_records, field) for field in CATEGORICAL_RAW_FIELDS}
        return self

    def transform(self, raw_records: Iterable[RawMemberRecord]) -> List[MemberRecord]:
        if not self.is_fitted:
            raise RuntimeError(
                "RobustPreprocessingPipeline must be fit() before transform() — "
                "call fit() on the train split first, or use fit_transform()."
            )

        records: List[MemberRecord] = []
        for r in raw_records:
            missing_field_count = sum(
                _is_missing(getattr(r, field)) for field in NUMERICAL_RAW_FIELDS
            ) + (1 if r.join_date is None else 0)

            # =====================
            # Target normalization (never imputed — that would be leakage)
            # =====================
            if r.churn is None:
                churn = np.nan
            else:
                churn = 1 if str(r.churn).strip().lower() == "yes" else 0

            # =====================
            # Numerical features — median imputation (learned by fit())
            # =====================
            age = self._impute_numeric(r.age, self._medians["age"])
            avg_workout_duration_min = self._impute_numeric(
                r.avg_workout_duration_min, self._medians["avg_workout_duration_min"]
            )
            avg_calories_burned = self._impute_numeric(
                r.avg_calories_burned, self._medians["avg_calories_burned"]
            )
            total_weight_lifted_kg = self._impute_numeric(
                r.total_weight_lifted_kg, self._medians["total_weight_lifted_kg"]
            )
            visits_per_month = self._impute_numeric(
                r.visits_per_month, self._medians["visits_per_month"]
            )

            # =====================
            # Categorical features — mode imputation (learned by fit())
            # =====================
            gender = self._impute_categorical(r.gender, self._modes["gender"], lowercase=True)
            membership_type = self._impute_categorical(r.membership_type, self._modes["membership_type"])
            favorite_exercise = self._impute_categorical(r.favorite_exercise, self._modes["favorite_exercise"])

            records.append(
                MemberRecord(
                    member_id=str(r.member_id),
                    age=age,
                    gender=gender,
                    membership_type=membership_type,
                    join_date=r.join_date,
                    last_visit_date=r.last_visit_date,
                    favorite_exercise=favorite_exercise,
                    avg_workout_duration_min=avg_workout_duration_min,
                    avg_calories_burned=avg_calories_burned,
                    total_weight_lifted_kg=total_weight_lifted_kg,
                    visits_per_month=visits_per_month,
                    churn=churn,
                    missing_field_count=missing_field_count,
                )
            )

        return records

    def save(self, path: Union[str, Path]) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfit RobustPreprocessingPipeline.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Union[str, Path]) -> "RobustPreprocessingPipeline":
        return joblib.load(Path(path))

    def _warn_on_high_missing_rate(self, raw_records: List[RawMemberRecord], n: int) -> None:
        for field in NUMERICAL_RAW_FIELDS + CATEGORICAL_RAW_FIELDS + ["join_date"]:
            missing = sum(_is_missing(getattr(r, field)) for r in raw_records)
            rate = missing / n
            if rate > self.column_drop_threshold:
                self.logger.warning(
                    f"Column '{field}' is {rate:.0%} missing (> {self.column_drop_threshold:.0%} "
                    "threshold) — review before trusting it for training; imputation alone may "
                    "not be enough."
                )

    @staticmethod
    def _median(raw_records: List[RawMemberRecord], field: str) -> float:
        values = [getattr(r, field) for r in raw_records if not _is_missing(getattr(r, field))]
        return float(np.median(values)) if values else float("nan")

    @staticmethod
    def _mode(raw_records: List[RawMemberRecord], field: str) -> str:
        values = [
            str(getattr(r, field)).strip()
            for r in raw_records
            if not _is_missing(getattr(r, field))
        ]
        if not values:
            return "UNKNOWN"
        unique_values, counts = np.unique(values, return_counts=True)
        return str(unique_values[np.argmax(counts)])

    @staticmethod
    def _impute_numeric(value, median: float) -> float:
        return float(median) if _is_missing(value) else float(value)

    @staticmethod
    def _impute_categorical(value, mode: str, lowercase: bool = False) -> str:
        result = mode if (_is_missing(value) or not str(value).strip()) else str(value).strip()
        return result.lower() if lowercase else result
