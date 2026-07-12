def test_training_produces_a_model_artifact_with_expected_features(trained_environment):
    artifact = trained_environment["artifact"]

    assert artifact.model_path.endswith("_model.cbm")
    assert "gender" in artifact.categorical_features
    assert "age" in artifact.numerical_features
    assert set(artifact.feature_names) == set(artifact.numerical_features) | set(artifact.categorical_features)


def test_model_artifact_file_and_preprocessing_pipeline_are_persisted_under_temp_root(trained_environment):
    from pathlib import Path

    root = trained_environment["root"]
    artifact = trained_environment["artifact"]

    model_path = Path(artifact.model_path)
    assert model_path.exists()
    assert model_path.is_relative_to(root)

    preprocessing_candidates = list((root / "artifacts" / "models").glob("*_preprocessing.joblib"))
    assert len(preprocessing_candidates) == 1


def test_get_trained_model_and_pipeline_resolve_against_temp_root(trained_environment):
    from churn_gym.presentation.api.model.retrieval import (
        get_fitted_preprocessing_pipeline,
        get_trained_model,
    )

    predictor = get_trained_model()
    pipeline = get_fitted_preprocessing_pipeline()

    assert pipeline.is_fitted
    assert str(predictor.model_path) == trained_environment["artifact"].model_path


def test_full_predict_use_case_returns_scores_for_the_held_out_test_split(trained_environment):
    from churn_gym.application.use_cases.build_features import BuildFeaturesUseCase
    from churn_gym.application.use_cases.predict import PredictUseCase
    from churn_gym.domain.services.threshold_service import ThresholdConfig, ThresholdService
    from churn_gym.infrastructure.ml.features.advanced_feature_engineering import (
        AdvancedFeatureEngineeringPipeline,
    )
    from churn_gym.presentation.api.model.retrieval import (
        get_fitted_preprocessing_pipeline,
        get_trained_model,
    )

    pipeline = get_fitted_preprocessing_pipeline()
    predictor = get_trained_model()
    predict_uc = PredictUseCase(predictor, ThresholdService(ThresholdConfig()))
    feature_uc = BuildFeaturesUseCase(AdvancedFeatureEngineeringPipeline())

    test_raw_records = trained_environment["test_raw_records"]
    members = pipeline.transform(test_raw_records)
    features = feature_uc.execute(members)
    predictions = predict_uc.execute(features)

    assert len(predictions) == len(test_raw_records)
    assert all(0.0 <= p.churn_probability <= 1.0 for p in predictions)
    assert all(p.churn_label in (0, 1) for p in predictions)


def test_predictor_score_on_empty_batch_returns_empty_list_not_a_crash(trained_environment):
    from churn_gym.presentation.api.model.retrieval import get_trained_model

    predictor = get_trained_model()
    assert predictor.score([]) == []
