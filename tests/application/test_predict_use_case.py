from churn_gym.application.use_cases.predict import PredictUseCase
from churn_gym.domain.services.threshold_service import ThresholdConfig, ThresholdService


class FakePredictor:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.scored_features = None

    def score(self, features):
        self.scored_features = features
        return self.probabilities


def make_threshold_service():
    return ThresholdService(ThresholdConfig(threshold=0.5, medium_risk=0.35, high_risk=0.7))


def test_execute_passes_features_through_to_predictor():
    predictor = FakePredictor([0.1])
    use_case = PredictUseCase(predictor, make_threshold_service())

    use_case.execute(["feature_vector_1"])

    assert predictor.scored_features == ["feature_vector_1"]


def test_execute_maps_each_probability_to_a_decision():
    predictor = FakePredictor([0.1, 0.4, 0.9])
    use_case = PredictUseCase(predictor, make_threshold_service())

    predictions = use_case.execute(["f1", "f2", "f3"])

    assert [p.churn_probability for p in predictions] == [0.1, 0.4, 0.9]
    assert [p.churn_label for p in predictions] == [0, 0, 1]
    assert [p.risk_level for p in predictions] == ["low", "medium", "high"]
    assert all(p.threshold_used == 0.5 for p in predictions)


def test_execute_on_empty_batch_returns_empty_list():
    predictor = FakePredictor([])
    use_case = PredictUseCase(predictor, make_threshold_service())

    assert use_case.execute([]) == []
