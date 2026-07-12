# src/churn_gym/infrastructure/ml/models/catboost_classifier.py

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostClassifier, Pool

from churn_gym.domain.entities.feature_vector import FeatureVector
from churn_gym.domain.entities.model_artifact import ModelArtifact
from churn_gym.domain.interfaces.experiment_tracker import ExperimentTracker
from churn_gym.domain.interfaces.model_trainer import ModelTrainer
from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger
from churn_gym.infrastructure.ml.features.features_selection import (
    CATEGORICAL_FEATURES,
    FEATURES_ALL,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)
from churn_gym.infrastructure.tracking.run_name_generator import generate_run_name
from churn_gym.infrastructure.utils.config_loader import load_yaml_config
from churn_gym.infrastructure.utils.root_finder import get_repository_root


class CatBoostTrainer(ModelTrainer):
    """
    CatBoost trainer with full MLflow tracking.

    Responsibilities:
    - Train a CatBoost model against an explicit, separate held-out eval set
      (never the training data itself — see `train()`)
    - Log parameters, per-iteration train/validation metrics, and artifacts
    - Generate train-vs-validation training curves
    - Compute and visualize feature importances
    """

    def __init__(
        self,
        config: dict,
        tracker: ExperimentTracker,
    ):
        config = dict(config)
        self.early_stopping_rounds: Optional[int] = config.pop("early_stopping_rounds", None)
        self.config = config
        self.tracker = tracker
        self.logger = LoguruLogger()

        self.run_name = generate_run_name("CATB")
        self.tracker.start_run(run_name=self.run_name)

        root = get_repository_root()
        cfg = load_yaml_config(root / "configs/paths.yaml")

        self.output_models_dir = root / Path(cfg["paths"]["models_dir"])
        self.output_models_dir.mkdir(parents=True, exist_ok=True)

        self.output_reports_dir = root / Path(cfg["paths"]["reports_dir"])
        self.output_reports_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        features: List[FeatureVector],
        eval_features: List[FeatureVector],
    ) -> ModelArtifact:
        """
        Trains on `features` and evaluates on `eval_features` — a separate,
        held-out set the model never trains on. `eval_features` is required
        (not optional) on purpose: passing the training data as its own eval
        set silently turns every logged metric into a training-set metric,
        which is exactly the bug this signature is designed to make
        impossible to reintroduce by accident.
        """
        if not eval_features:
            raise ValueError(
                "eval_features must be a non-empty, held-out FeatureVector list — "
                "training and evaluating on the same data hides overfitting. "
                "Use DatasetSplitter to produce a real train/eval split."
            )

        self.logger.info("Starting CatBoost training")

        # =============================
        # Data preparation
        # =============================
        train_df = pd.DataFrame([f.__dict__ for f in features])
        eval_df = pd.DataFrame([f.__dict__ for f in eval_features])

        y_train = train_df[TARGET_COLUMN]
        X_train = train_df[FEATURES_ALL]
        y_eval = eval_df[TARGET_COLUMN]
        X_eval = eval_df[FEATURES_ALL]

        self.logger.debug(f"Shape X_train={X_train.shape}, X_eval={X_eval.shape}")
        self.logger.info(f"Number of features: {X_train.shape[1]}")

        train_pool = Pool(data=X_train, label=y_train, cat_features=CATEGORICAL_FEATURES)
        eval_pool = Pool(data=X_eval, label=y_eval, cat_features=CATEGORICAL_FEATURES)

        # =============================
        # Model
        # =============================
        model = CatBoostClassifier(**self.config)

        # =============================
        # Training + MLflow tracking
        # =============================
        with self.tracker:
            # 1. Parameters
            self.tracker.log_params(self.config)
            if self.early_stopping_rounds is not None:
                self.tracker.log_params({"early_stopping_rounds": self.early_stopping_rounds})

            # 2. Training against a real held-out eval set
            model.fit(
                train_pool,
                eval_set=eval_pool,
                use_best_model=self.early_stopping_rounds is not None,
                early_stopping_rounds=self.early_stopping_rounds,
                verbose=100,
            )

            # 3. Per-iteration train/validation metrics
            evals_result = model.get_evals_result()
            for split_name, metrics in evals_result.items():  # "learn" / "validation"
                for metric_name, values in metrics.items():
                    for step, value in enumerate(values):
                        self.tracker.log_metrics({f"{split_name}_{metric_name}": value})

            # 4. Training curves (train vs. validation)
            self._log_training_curves(evals_result)

            # 5. Held-out metrics, computed once on the untouched eval set
            eval_metrics = self._log_holdout_metrics(model, X_eval, y_eval)

            # 6. Feature importances
            _ = self._log_feature_importances(model, X_train)

            # 7. Save the model
            model_path = self.output_models_dir / f"{self.run_name.lower()}_model.cbm"
            model.save_model(model_path)

            self.logger.info(f"Model saved: {model_path}")
            self.tracker.log_artifact(str(model_path))

        self.logger.info(f"CatBoost training complete — holdout AUC: {eval_metrics['eval_auc']:.4f}")

        return ModelArtifact(
            model_path=str(model_path),
            numerical_features=NUMERICAL_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            feature_names=list(X_train.columns),
        )

    # ------------------------------------------------------------------
    # Utils
    # ------------------------------------------------------------------
    def _log_training_curves(self, evals_result: dict) -> None:
        """Plots train vs. validation curves per metric and logs them to MLflow."""
        metric_names = set()
        for metrics in evals_result.values():
            metric_names.update(metrics.keys())

        for metric_name in metric_names:
            plt.figure(figsize=(8, 5))
            for split_name, metrics in evals_result.items():
                if metric_name in metrics:
                    plt.plot(metrics[metric_name], label=split_name)
            plt.xlabel("Iteration")
            plt.ylabel(metric_name)
            plt.title(f"Training Curve — {metric_name} (train vs. validation)")
            plt.legend()
            plt.grid(True)

            plot_path = self.output_reports_dir / f"{self.run_name.lower()}_training_curve_{metric_name}.png"
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()

            self.tracker.log_artifact(str(plot_path))

    def _log_holdout_metrics(
        self,
        model: CatBoostClassifier,
        X_eval: pd.DataFrame,
        y_eval: pd.Series,
    ) -> dict:
        """Computes AUC/accuracy on the untouched eval set — the headline generalization numbers."""
        from sklearn.metrics import accuracy_score, roc_auc_score

        y_proba = model.predict_proba(X_eval)[:, 1]
        y_pred = model.predict(X_eval)

        metrics = {
            "eval_auc": float(roc_auc_score(y_eval, y_proba)),
            "eval_accuracy": float(accuracy_score(y_eval, y_pred)),
        }
        self.tracker.log_metrics(metrics)
        return metrics

    def _log_feature_importances(
        self,
        model: CatBoostClassifier,
        X: pd.DataFrame,
        top_n: int = 20,
    ) -> pd.DataFrame:
        """Computes, saves, and logs CatBoost feature importances."""
        self.logger.info("Computing CatBoost feature importances")

        importances = model.get_feature_importance(
            type="PredictionValuesChange"
        )

        importance_df = pd.DataFrame(
            {
                "feature": X.columns,
                "importance": importances,
            }
        ).sort_values("importance", ascending=False)

        csv_path = self.output_reports_dir / f"{self.run_name.lower()}_feature_importances.csv"
        importance_df.to_csv(csv_path, index=False)
        self.tracker.log_artifact(str(csv_path))

        top_features = importance_df.head(top_n)

        plt.figure(figsize=(10, 6))
        plt.barh(
            top_features["feature"][::-1],
            top_features["importance"][::-1],
        )
        plt.xlabel("Importance")
        plt.title(f"Top {top_n} Feature Importances (CatBoost)")
        plt.grid(True)

        plot_path = self.output_reports_dir / f"{self.run_name.lower()}_feature_importances.png"
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()

        self.tracker.log_artifact(str(plot_path))

        return importance_df
