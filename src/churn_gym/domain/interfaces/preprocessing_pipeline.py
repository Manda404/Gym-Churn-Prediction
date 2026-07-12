# src/churn_gym/domain/interfaces/preprocessing_pipeline.py
from abc import ABC, abstractmethod
from typing import Iterable

from churn_gym.domain.entities.member_record import MemberRecord
from churn_gym.domain.entities.raw_member_record import RawMemberRecord


class PreprocessingPipeline(ABC):
    """
    fit/transform, not a single stateless pass: any statistic a pipeline
    needs (e.g. imputation medians/modes) must be learned from `fit()` on
    training data only, then reused by `transform()` on any other split —
    computing those statistics from a batch that mixes train and
    calibration/test rows leaks information across the split.
    """

    @abstractmethod
    def fit(self, raw_records: Iterable[RawMemberRecord]) -> "PreprocessingPipeline":
        """Learns whatever statistics this pipeline needs from `raw_records` (train only)."""
        pass

    @abstractmethod
    def transform(self, raw_records: Iterable[RawMemberRecord]) -> list[MemberRecord]:
        """Applies statistics learned by `fit()` to clean/impute `raw_records`."""
        pass

    def fit_transform(self, raw_records: Iterable[RawMemberRecord]) -> list[MemberRecord]:
        records = list(raw_records)
        self.fit(records)
        return self.transform(records)
