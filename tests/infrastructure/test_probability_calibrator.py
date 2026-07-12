import numpy as np
import pytest
from churn_gym.infrastructure.ml.models.calibration_corrector import ProbabilityCalibrator


@pytest.fixture
def overconfident_predictions():
    rng = np.random.default_rng(0)
    n = 200
    y_true = rng.integers(0, 2, n)
    # systematically overconfident: raw probabilities are pushed toward 0/1
    raw = np.clip(y_true * 0.95 + (1 - y_true) * 0.05 + rng.normal(0, 0.05, n), 1e-3, 1 - 1e-3)
    return y_true, raw


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        ProbabilityCalibrator(method="not-a-real-method")


def test_calibrate_before_fit_raises():
    with pytest.raises(RuntimeError):
        ProbabilityCalibrator(method="platt").calibrate(np.array([0.5]))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_fit_and_calibrate_return_same_length_array(method, overconfident_predictions):
    y_true, raw = overconfident_predictions
    calibrator = ProbabilityCalibrator(method=method).fit(y_true, raw)
    calibrated = calibrator.calibrate(raw)

    assert len(calibrated) == len(raw)
    assert np.all((calibrated >= 0) & (calibrated <= 1))


def test_platt_output_is_monotonic_in_raw_probability(overconfident_predictions):
    y_true, raw = overconfident_predictions
    calibrator = ProbabilityCalibrator(method="platt").fit(y_true, raw)

    order = np.argsort(raw)
    calibrated_sorted = calibrator.calibrate(raw)[order]
    assert np.all(np.diff(calibrated_sorted) >= -1e-9)  # non-decreasing


def test_save_and_load_roundtrip(tmp_path, overconfident_predictions):
    y_true, raw = overconfident_predictions
    calibrator = ProbabilityCalibrator(method="isotonic").fit(y_true, raw)
    path = tmp_path / "calibrator.joblib"
    calibrator.save(path)

    loaded = ProbabilityCalibrator.load(path)
    assert np.allclose(loaded.calibrate(raw), calibrator.calibrate(raw))
