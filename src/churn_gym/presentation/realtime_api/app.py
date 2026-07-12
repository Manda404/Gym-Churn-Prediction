import time
import uuid
from datetime import datetime, timezone

import numpy as np

from churn_gym.application.use_cases.build_features import BuildFeaturesUseCase
from churn_gym.application.use_cases.predict import PredictUseCase
from churn_gym.domain.entities.raw_member_record import RawMemberRecord
from churn_gym.domain.services.threshold_service import ThresholdConfig, ThresholdService
from churn_gym.infrastructure.ml.features.advanced_feature_engineering import (
    AdvancedFeatureEngineeringPipeline,
)
from churn_gym.infrastructure.utils.config_loader import load_yaml_config
from churn_gym.infrastructure.utils.root_finder import get_repository_root
from churn_gym.presentation.api.model.retrieval import (
    get_fitted_preprocessing_pipeline,
    get_trained_model,
)
from churn_gym.presentation.api.schemas import RawMemberRecordSchema
from churn_gym.presentation.realtime_api.app_factory import create_realtime_app
from churn_gym.presentation.realtime_api.schemas import RealtimePredictionResponseSchema

# ===== App creation =====
app = create_realtime_app()

# ===== Wiring (infra → application) — same building blocks as the batch API,
# loaded once at process startup, not per-request =====
decision_cfg = load_yaml_config(get_repository_root() / "configs" / "inference.yaml")["decision"]
threshold_service = ThresholdService(ThresholdConfig(**decision_cfg))

predictor = get_trained_model()
preprocessing_pipeline = get_fitted_preprocessing_pipeline()
feature_uc = BuildFeaturesUseCase(AdvancedFeatureEngineeringPipeline())
predict_uc = PredictUseCase(predictor=predictor, threshold_service=threshold_service)

# Parsed once at startup: "catb_2026-07-12_20h16m10s909ms_model" -> "catb_2026-07-12_20h16m10s909ms"
MODEL_RUN_NAME = predictor.model_path.stem.removesuffix("_model")


# ===== Routes =====
@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "model_run_name": MODEL_RUN_NAME}


@app.post("/predict/realtime", tags=["realtime-prediction"], response_model=RealtimePredictionResponseSchema)
def predict_realtime(record: RawMemberRecordSchema) -> RealtimePredictionResponseSchema:
    """
    Scores exactly one member. Latency is measured around the same
    preprocess -> feature-engineer -> predict path the batch API runs, using
    the pipeline *fitted during training* (`get_fitted_preprocessing_pipeline`)
    so a single request never re-fits imputation statistics on itself.
    """
    start = time.perf_counter()

    raw_record = RawMemberRecord(**record.model_dump(), churn=np.nan)  # target unknown at inference time
    member_record = preprocessing_pipeline.transform([raw_record])[0]
    feature_vector = feature_uc.execute([member_record])[0]
    prediction = predict_uc.execute([feature_vector])[0]

    latency_ms = (time.perf_counter() - start) * 1000

    return RealtimePredictionResponseSchema(
        request_id=str(uuid.uuid4()),
        member_id=record.member_id,
        churn_probability=prediction.churn_probability,
        churn_label=prediction.churn_label,
        risk_level=prediction.risk_level,
        threshold_used=prediction.threshold_used,
        model_run_name=MODEL_RUN_NAME,
        latency_ms=round(latency_ms, 3),
        predicted_at=datetime.now(timezone.utc),
    )
