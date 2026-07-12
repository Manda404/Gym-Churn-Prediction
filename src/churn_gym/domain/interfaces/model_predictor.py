# src/churn_gym/domain/interfaces/model_predictor.py
from abc import ABC, abstractmethod
from typing import List

from churn_gym.domain.entities.feature_vector import FeatureVector


class ModelPredictor(ABC):

    @abstractmethod
    def score(self, features: List[FeatureVector]) -> List[float]:
        """
        Compute raw churn probabilities from domain feature vectors.

        Turning a probability into a `Prediction` (label, risk level,
        threshold used) is `PredictUseCase`'s job, via `ThresholdService` —
        this port only returns the model's raw scores.

        Returns:
            List[float]: churn probability per feature vector, in [0, 1]
        """
        pass
