"""
Session-scoped fixture that trains a tiny, real CatBoost model end-to-end
(split -> preprocess -> feature-engineer -> train) against a temp "repo root"
so the artifacts it writes never touch the actual project's `artifacts/`
directory, then imports the batch and real-time FastAPI apps against that
temp root.

Import order matters here: `fastapi_app.py` / `realtime_api/app.py` call
`get_trained_model()` / `get_fitted_preprocessing_pipeline()` at MODULE
level, so the temp-root patch for every module in the chain
(`root_finder` -> `retrieval` -> `catboost_classifier`) must be in place
*before* those two app modules are imported for the first time.
"""
from datetime import date
from typing import List

import numpy as np
import pytest
import yaml
from churn_gym.domain.entities.raw_member_record import RawMemberRecord


class FakeExperimentTracker:
    """No-op ExperimentTracker so training doesn't need a real MLflow backend."""

    def __init__(self):
        self.params = {}
        self.metrics = []

    def setup_experiment(self, name):
        return name

    def start_run(self, run_name=None):
        pass

    def log_params(self, params):
        self.params.update(params)

    def log_metrics(self, metrics):
        self.metrics.append(dict(metrics))

    def log_artifact(self, path):
        pass

    def end_run(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _make_raw_records(n: int = 60) -> List[RawMemberRecord]:
    rng = np.random.default_rng(7)
    records = []
    for i in range(n):
        low_engagement = i % 3 == 0
        visits = float(rng.uniform(1, 6)) if low_engagement else float(rng.uniform(15, 28))
        records.append(
            RawMemberRecord(
                member_id=str(i),
                name=f"Member {i}",
                age=None if i % 11 == 0 else float(rng.integers(18, 60)),
                gender="Female" if i % 2 else "Male",
                address=None,
                phone_number=None,
                membership_type=["Monthly", "Quarterly", "Yearly"][i % 3],
                join_date=date(2023, 1, 1),
                last_visit_date=date(2026, 1, 1),
                favorite_exercise=["Squats", "Deadlift", "Bench Press"][i % 3],
                avg_workout_duration_min=float(rng.uniform(20, 90)),
                avg_calories_burned=float(rng.uniform(200, 800)),
                total_weight_lifted_kg=float(rng.uniform(500, 8000)),
                visits_per_month=None if i % 13 == 0 else visits,
                churn="Yes" if low_engagement else "No",
            )
        )
    return records


@pytest.fixture(scope="session")
def trained_environment(tmp_path_factory):
    from churn_gym.application.use_cases.build_features import BuildFeaturesUseCase
    from churn_gym.infrastructure.ml.features.advanced_feature_engineering import (
        AdvancedFeatureEngineeringPipeline,
    )
    from churn_gym.infrastructure.ml.models import catboost_classifier as catboost_classifier_module
    from churn_gym.infrastructure.ml.preprocessing.dataset_splitter import DatasetSplitter
    from churn_gym.infrastructure.ml.preprocessing.robust_preprocessing_pipeline import (
        RobustPreprocessingPipeline,
    )
    from churn_gym.infrastructure.utils import root_finder as root_finder_module
    from churn_gym.presentation.api.model import retrieval as retrieval_module

    root = tmp_path_factory.mktemp("e2e_root")
    (root / "configs").mkdir()
    (root / "artifacts" / "models").mkdir(parents=True)
    (root / "artifacts" / "reports").mkdir(parents=True)

    paths_cfg = {
        "paths": {
            "data_raw_dir": "data",
            "models_dir": "artifacts/models",
            "reports_dir": "artifacts/reports",
            "logger_dir": "logs",
            "production_logs_dir": "data/production_logs",
        }
    }
    (root / "configs" / "paths.yaml").write_text(yaml.dump(paths_cfg))

    inference_cfg = {
        "model": {"type": "catboost"},
        "decision": {"threshold": 0.5, "medium_risk": 0.35, "high_risk": 0.7},
    }
    (root / "configs" / "inference.yaml").write_text(yaml.dump(inference_cfg))

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(root_finder_module, "get_repository_root", lambda add_to_sys_path=False: root)
    monkeypatch.setattr(retrieval_module, "get_repository_root", lambda: root)
    monkeypatch.setattr(catboost_classifier_module, "get_repository_root", lambda: root)

    raw_records = _make_raw_records()
    split = DatasetSplitter(train_size=0.6, calibration_size=0.0, test_size=0.4, random_state=42).split(raw_records)

    pipeline = RobustPreprocessingPipeline().fit(split.train)
    train_members = pipeline.transform(split.train)
    test_members = pipeline.transform(split.test)

    feature_uc = BuildFeaturesUseCase(AdvancedFeatureEngineeringPipeline(reference_date=date(2026, 6, 1)))
    train_features = feature_uc.execute(train_members)
    test_features = feature_uc.execute(test_members)

    tracker = FakeExperimentTracker()
    trainer = catboost_classifier_module.CatBoostTrainer(
        config={"iterations": 5, "learning_rate": 0.3, "depth": 3, "verbose": False, "random_seed": 42},
        tracker=tracker,
    )
    artifact = trainer.train(train_features, test_features)

    pipeline_path = root / "artifacts" / "models" / f"{trainer.run_name.lower()}_preprocessing.joblib"
    pipeline.save(pipeline_path)

    # First import of these two modules in the whole test session: their
    # `get_repository_root` binds to the already-patched `root_finder_module`
    # function, and `get_trained_model()`/`get_fitted_preprocessing_pipeline()`
    # resolve through the already-patched `retrieval_module`.
    import churn_gym.presentation.api.fastapi_app as fastapi_app_module
    import churn_gym.presentation.realtime_api.app as realtime_app_module

    yield {
        "root": root,
        "artifact": artifact,
        "fastapi_app_module": fastapi_app_module,
        "realtime_app_module": realtime_app_module,
        "test_raw_records": split.test,
    }

    monkeypatch.undo()


@pytest.fixture(scope="session")
def batch_api_client(trained_environment):
    from fastapi.testclient import TestClient

    with TestClient(trained_environment["fastapi_app_module"].app) as client:
        yield client


@pytest.fixture(scope="session")
def realtime_api_client(trained_environment):
    from fastapi.testclient import TestClient

    with TestClient(trained_environment["realtime_app_module"].app) as client:
        yield client
