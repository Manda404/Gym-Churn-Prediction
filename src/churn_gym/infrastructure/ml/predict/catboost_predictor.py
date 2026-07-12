# src/churn_gym/infrastructure/ml/predict/catboost_predictor.py
from pathlib import Path
from typing import Union

import pandas as pd
from catboost import CatBoostClassifier
from churn_gym.domain.entities.feature_vector import FeatureVector
from churn_gym.domain.interfaces.model_predictor import ModelPredictor
from churn_gym.infrastructure.ml.features.features_selection import FEATURES_ALL


class CatBoostPredictor(ModelPredictor):

    def __init__(self, model_path: Union[str, Path]):  # categorical_features: list[str]
        self.model_path = Path(model_path)
        self.model = CatBoostClassifier()
        self.model.load_model(self.model_path)

    def score(self, features: list[FeatureVector]) -> list[float]:
        if not features:
            return []
        df = pd.DataFrame([f.__dict__ for f in features])
        probs = self.model.predict_proba(df[FEATURES_ALL])[:, 1]
        return [float(p) for p in probs]
