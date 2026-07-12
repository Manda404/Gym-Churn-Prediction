# src/churn_gym/application/use_cases/train_model.py
from typing import List

from churn_gym.domain.entities.feature_vector import FeatureVector
from churn_gym.domain.entities.model_artifact import ModelArtifact
from churn_gym.domain.interfaces.model_trainer import ModelTrainer


class TrainModelUseCase:

    def __init__(self, trainer: ModelTrainer):
        self.trainer = trainer

    def execute(
        self,
        features: List[FeatureVector],
        eval_features: List[FeatureVector],
    ) -> ModelArtifact:
        return self.trainer.train(features, eval_features)
