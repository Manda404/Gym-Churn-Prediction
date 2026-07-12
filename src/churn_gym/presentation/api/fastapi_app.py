from typing import List

import numpy as np

from churn_gym.application.use_cases.build_features import BuildFeaturesUseCase
from churn_gym.application.use_cases.predict import PredictUseCase
from churn_gym.application.use_cases.preprocess_dataset import PreprocessDatasetUseCase
from churn_gym.domain.entities.raw_member_record import RawMemberRecord
from churn_gym.domain.services.threshold_service import (
    ThresholdConfig,
    ThresholdService,
)
from churn_gym.infrastructure.ml.features.advanced_feature_engineering import (
    AdvancedFeatureEngineeringPipeline,
)
from churn_gym.infrastructure.utils.config_loader import load_yaml_config
from churn_gym.infrastructure.utils.root_finder import get_repository_root
from churn_gym.presentation.api.app_factory import create_app
from churn_gym.presentation.api.model.retrieval import (
    get_fitted_preprocessing_pipeline,
    get_trained_model,
)
from churn_gym.presentation.api.schemas import RawMemberRecordSchema

# ===== App creation =====
app = create_app()

# ===== Wiring (infra → application) =====
decision_cfg = load_yaml_config(get_repository_root() / "configs" / "inference.yaml")["decision"]
threshold_service = ThresholdService(ThresholdConfig(**decision_cfg))

predictor = get_trained_model()

predict_uc = PredictUseCase(
    predictor=predictor,
    threshold_service=threshold_service,
)

# Loads the pipeline fitted on the training split (not a fresh instance) —
# imputation statistics must come from training, never from the live request.
preprocess_uc = PreprocessDatasetUseCase(get_fitted_preprocessing_pipeline())
feature_uc = BuildFeaturesUseCase(AdvancedFeatureEngineeringPipeline())

# ===== Routes =====
@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


@app.post("/predict", tags=["prediction"])
def predict(records: List[RawMemberRecordSchema]):
    raw_records = [
        RawMemberRecord(
            **r.model_dump(),
            churn=np.nan,  # target absent at inference time
        )
        for r in records
    ]

    # transform(), not execute()/fit_transform(): the pipeline is already
    # fitted on the training split — refitting on a single live request
    # would silently overwrite those statistics with meaningless single-batch
    # values (and eventually is a form of leakage in reverse: the imputation
    # would depend on whatever else happens to be in the same request).
    member_records = preprocess_uc.transform(raw_records)
    feature_vectors = feature_uc.execute(member_records)

    return predict_uc.execute(feature_vectors)
