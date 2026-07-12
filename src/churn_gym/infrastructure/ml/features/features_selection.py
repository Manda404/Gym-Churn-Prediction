# src/churn_gym/infrastructure/ml/features/features_selection.py
"""
Feature contract, loaded from configs/features.yaml — the single source of
truth for which columns feed the model. Editing the feature list is a config
change, not a code change; every call site (CatBoostTrainer, CatBoostPredictor,
notebooks) imports the constants below, so nothing else needs to change.
"""
from churn_gym.infrastructure.utils.config_loader import load_yaml_config
from churn_gym.infrastructure.utils.root_finder import get_repository_root

_config = load_yaml_config(get_repository_root() / "configs" / "features.yaml")

NUMERICAL_FEATURES = list(_config["numerical_features"])
CATEGORICAL_FEATURES = list(_config["categorical_features"])
ID_COLUMN = _config["id_column"]
TARGET_COLUMN = _config["target_column"]

FEATURES_ALL = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
