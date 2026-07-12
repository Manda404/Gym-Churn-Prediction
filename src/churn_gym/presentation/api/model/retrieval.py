from pathlib import Path

from churn_gym.infrastructure.ml.predict.catboost_predictor import CatBoostPredictor
from churn_gym.infrastructure.ml.preprocessing.robust_preprocessing_pipeline import (
    RobustPreprocessingPipeline,
)
from churn_gym.infrastructure.utils.config_loader import load_yaml_config
from churn_gym.infrastructure.utils.root_finder import get_repository_root


def _latest_by_mtime(paths) -> Path:
    # Not sorted by filename: a leftover legacy file (e.g. a hand-copied
    # `catboost_model.cbm` from before timestamped filenames) can sort after
    # every real `catb_<timestamp>_model.cbm` alphabetically while being the
    # oldest file on disk. Modification time is what actually means "latest".
    return max(paths, key=lambda p: p.stat().st_mtime)


def get_trained_model() -> CatBoostPredictor:
    """
    Load and return a trained CatBoost predictor from the most recently
    trained model artifact.

    `CatBoostTrainer` saves each run as a timestamped `{run_name}_model.cbm`
    (see `catboost_classifier.py`) — there is no file literally named
    `catboost_model.cbm`, so this resolves the latest `*_model.cbm` in
    `models_dir` by modification time instead of assuming a fixed name.
    """
    root = get_repository_root()
    config_path = root / "configs/paths.yaml"
    cfg = load_yaml_config(config_path)

    models_dir = root / Path(cfg["paths"]["models_dir"])
    candidates = list(models_dir.glob("*_model.cbm"))
    if not candidates:
        raise FileNotFoundError(
            f"No trained model found in {models_dir} (expected a '*_model.cbm' file "
            "produced by CatBoostTrainer — run notebooks/04_train_catboost.ipynb first)."
        )

    model_path = _latest_by_mtime(candidates)
    predictor = CatBoostPredictor(
        model_path=model_path
    )
    return predictor


def get_fitted_preprocessing_pipeline() -> RobustPreprocessingPipeline:
    """
    Load the most recently *fitted* preprocessing pipeline (imputation
    medians/modes learned on the training split — see
    `notebooks/04_train_catboost.ipynb`, which saves it alongside the model).

    Loading a fitted pipeline instead of instantiating a fresh one is what
    keeps serving leakage-safe: a fresh `RobustPreprocessingPipeline()` has
    no statistics to impute with, and fitting one on a single live request
    would compute a "median" from N=1 rows, which is meaningless.
    """
    root = get_repository_root()
    config_path = root / "configs/paths.yaml"
    cfg = load_yaml_config(config_path)

    models_dir = root / Path(cfg["paths"]["models_dir"])
    candidates = list(models_dir.glob("*_preprocessing.joblib"))
    if not candidates:
        raise FileNotFoundError(
            f"No fitted preprocessing pipeline found in {models_dir} (expected a "
            "'*_preprocessing.joblib' file — run notebooks/04_train_catboost.ipynb first)."
        )

    return RobustPreprocessingPipeline.load(_latest_by_mtime(candidates))
