import numpy as np
import pandas as pd
from churn_gym.infrastructure.ml.metrics.drift_metrics import DriftMetricsEvaluator


def test_identical_distributions_show_no_drift():
    rng = np.random.default_rng(0)
    values = rng.normal(50, 10, 500)
    evaluator = DriftMetricsEvaluator(n_bins=10)

    metrics = evaluator.evaluate_column(values, values.copy())

    assert metrics["psi"] < 0.01
    assert metrics["ks_pvalue"] > 0.9


def test_shifted_distribution_is_flagged_as_drifted():
    rng = np.random.default_rng(0)
    expected = rng.normal(50, 10, 500)
    actual = rng.normal(90, 10, 500)  # shifted by 4 standard deviations
    evaluator = DriftMetricsEvaluator(n_bins=10)

    metrics = evaluator.evaluate_column(expected, actual)

    assert metrics["psi"] > 0.25  # "significant shift" per the PSI rule of thumb
    assert metrics["ks_pvalue"] < 0.05


def test_constant_column_does_not_crash():
    evaluator = DriftMetricsEvaluator(n_bins=10)
    constant = np.full(50, 42.0)
    metrics = evaluator.evaluate_column(constant, constant)
    assert metrics["psi"] == 0.0


def test_evaluate_reports_one_row_per_column():
    rng = np.random.default_rng(1)
    expected_df = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(0, 1, 100)})
    actual_df = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(5, 1, 100)})

    evaluator = DriftMetricsEvaluator()
    result = evaluator.evaluate(expected_df, actual_df, ["a", "b"])

    assert list(result.index) == ["a", "b"]
    assert result.loc["b", "psi"] > result.loc["a", "psi"]  # column "b" was shifted, "a" wasn't


def test_plot_distributions_writes_a_file(tmp_path):
    rng = np.random.default_rng(2)
    expected_df = pd.DataFrame({"x": rng.normal(0, 1, 50)})
    actual_df = pd.DataFrame({"x": rng.normal(0, 1, 50)})

    evaluator = DriftMetricsEvaluator()
    output_path = tmp_path / "drift.png"
    result_path = evaluator.plot_distributions(expected_df, actual_df, ["x"], output_path)

    assert result_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
