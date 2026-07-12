import numpy as np
from churn_gym.infrastructure.ml.metrics.calibration_metrics import CalibrationMetricsEvaluator


def test_brier_score_is_zero_for_perfect_predictions():
    evaluator = CalibrationMetricsEvaluator()
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([0.0, 1.0, 0.0, 1.0])
    assert evaluator.brier_score(y_true, y_proba) == 0.0


def test_brier_score_is_worst_for_confidently_wrong_predictions():
    evaluator = CalibrationMetricsEvaluator()
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([1.0, 0.0, 1.0, 0.0])
    assert evaluator.brier_score(y_true, y_proba) == 1.0


def test_brier_score_always_predicting_half_is_quarter():
    evaluator = CalibrationMetricsEvaluator()
    y_true = np.array([0, 1, 0, 1, 1])
    y_proba = np.full(5, 0.5)
    assert evaluator.brier_score(y_true, y_proba) == 0.25


def test_expected_calibration_error_is_zero_when_perfectly_calibrated():
    evaluator = CalibrationMetricsEvaluator(n_bins=2)
    # Bin [0, 0.5): predicted 0.2, observed frequency 0.2 (1/5). Bin [0.5, 1]: predicted 0.8, observed 0.8 (4/5).
    y_proba = np.array([0.2] * 5 + [0.8] * 5)
    y_true = np.array([1, 0, 0, 0, 0] + [1, 1, 1, 1, 0])
    ece = evaluator.expected_calibration_error(y_true, y_proba)
    assert ece < 1e-9


def test_expected_calibration_error_detects_miscalibration():
    evaluator = CalibrationMetricsEvaluator(n_bins=2)
    # Model always predicts high probability, but true rate is low -> large ECE.
    y_proba = np.full(10, 0.9)
    y_true = np.zeros(10)
    assert evaluator.expected_calibration_error(y_true, y_proba) > 0.5


def test_evaluate_returns_all_three_metrics():
    evaluator = CalibrationMetricsEvaluator()
    result = evaluator.evaluate(np.array([0, 1]), np.array([0.1, 0.9]))
    assert set(result.keys()) == {"brier_score", "expected_calibration_error", "maximum_calibration_error"}


def test_plot_reliability_diagram_writes_a_file(tmp_path):
    evaluator = CalibrationMetricsEvaluator(n_bins=3)
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 30)
    y_proba = rng.uniform(0, 1, 30)

    output_path = tmp_path / "reliability.png"
    result_path = evaluator.plot_reliability_diagram({"raw": (y_true, y_proba)}, output_path)

    assert result_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
