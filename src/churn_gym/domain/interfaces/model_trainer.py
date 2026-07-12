# src/churn_gym/domain/interfaces/model_trainer.py
from abc import ABC, abstractmethod
from typing import List

from churn_gym.domain.entities.feature_vector import FeatureVector
from churn_gym.domain.entities.model_artifact import ModelArtifact


class ModelTrainer(ABC):

    @abstractmethod
    def train(
        self,
        features: List[FeatureVector],
        eval_features: List[FeatureVector],
    ) -> ModelArtifact:
        """
        Trains on `features`, evaluates on `eval_features` — a separate,
        held-out set. Implementations must not use `features` for both
        training and evaluation; doing so hides overfitting.
        """
        pass
