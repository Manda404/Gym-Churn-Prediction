# src/churn_gym/application/use_cases/preprocess_dataset.py
from typing import Iterable, List

from churn_gym.domain.entities.member_record import MemberRecord
from churn_gym.domain.entities.raw_member_record import RawMemberRecord
from churn_gym.domain.interfaces.preprocessing_pipeline import PreprocessingPipeline


class PreprocessDatasetUseCase:
    """
    Thin orchestrator around a `PreprocessingPipeline`. Exposes fit/transform
    separately (not just a combined pass) so callers can fit imputation
    statistics on a train split and apply them, unchanged, to calibration/test
    splits or live inference requests — this is what keeps preprocessing
    leakage-safe.
    """

    def __init__(self, pipeline: PreprocessingPipeline):
        self.pipeline = pipeline

    def fit(self, raw_records: Iterable[RawMemberRecord]) -> "PreprocessDatasetUseCase":
        self.pipeline.fit(raw_records)
        return self

    def transform(self, raw_records: Iterable[RawMemberRecord]) -> List[MemberRecord]:
        return self.pipeline.transform(raw_records)

    def execute(self, raw_records: Iterable[RawMemberRecord]) -> List[MemberRecord]:
        """Fits and transforms the same batch — use only when there's no train/test split to respect."""
        return self.pipeline.fit_transform(raw_records)
