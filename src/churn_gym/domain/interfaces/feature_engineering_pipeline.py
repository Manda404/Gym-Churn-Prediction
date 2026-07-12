# src/churn_gym/domain/interfaces/feature_engineering_pipeline.py
from abc import ABC, abstractmethod
from typing import Iterable

from churn_gym.domain.entities.member_record import MemberRecord


class FeatureEngineeringPipeline(ABC):

    @abstractmethod
    def run(
        self, records: Iterable[MemberRecord]
    ) -> list[MemberRecord]:
        pass
