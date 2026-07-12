import pytest
from churn_gym.domain.services.threshold_service import ThresholdConfig, ThresholdService


@pytest.fixture
def service() -> ThresholdService:
    return ThresholdService(ThresholdConfig(threshold=0.5, medium_risk=0.35, high_risk=0.7))


def test_default_config_matches_configs_inference_yaml():
    # configs/inference.yaml's `decision:` block should match these defaults —
    # if it doesn't, ThresholdConfig(**decision_cfg) still wins at runtime,
    # but the defaults document the intended baseline.
    config = ThresholdConfig()
    assert config.threshold == 0.5
    assert config.medium_risk == 0.35
    assert config.high_risk == 0.7


@pytest.mark.parametrize(
    "probability, expected_label, expected_risk",
    [
        (0.0, 0, "low"),
        (0.10, 0, "low"),
        (0.34, 0, "low"),
        (0.35, 0, "medium"),  # medium_risk boundary is inclusive
        (0.49, 0, "medium"),
        (0.50, 1, "medium"),  # decision threshold is inclusive, independent of risk band
        (0.69, 1, "medium"),
        (0.70, 1, "high"),  # high_risk boundary is inclusive
        (1.0, 1, "high"),
    ],
)
def test_to_decision_boundaries(service, probability, expected_label, expected_risk):
    label, risk, threshold_used = service.to_decision(probability)
    assert label == expected_label
    assert risk == expected_risk
    assert threshold_used == 0.5


def test_to_decision_returns_configured_threshold():
    service = ThresholdService(ThresholdConfig(threshold=0.42, medium_risk=0.2, high_risk=0.8))
    _, _, threshold_used = service.to_decision(0.5)
    assert threshold_used == 0.42


def test_label_and_risk_are_independent_scales():
    # A probability can cross the decision threshold without being "high risk",
    # and vice versa — the two scales are configured independently on purpose.
    service = ThresholdService(ThresholdConfig(threshold=0.9, medium_risk=0.1, high_risk=0.2))
    label, risk, _ = service.to_decision(0.5)
    assert label == 0  # below the (deliberately high) decision threshold
    assert risk == "high"  # but well above the (deliberately low) risk bands
