from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger


class DriftMetricsEvaluator:
    """
    Compares two samples of the same numeric column (e.g. train vs. test,
    or original vs. synthetic data) and reports whether their distributions
    have meaningfully diverged.

    Mirrors `CalibrationMetricsEvaluator`'s shape: metric computation +
    a plotting helper, both usable standalone or from a notebook.

    - Population Stability Index (PSI): a quantile-binned divergence score.
      Rule of thumb: < 0.1 no significant shift, 0.1-0.25 moderate shift,
      > 0.25 significant shift — the reference (`expected`) sample defines
      the bin edges, so PSI is not symmetric (compute it in the direction
      you actually care about: "did production drift away from training?").
    - Kolmogorov-Smirnov (KS) test: a non-parametric test for whether two
      samples come from the same continuous distribution. `p_value < 0.05`
      is the conventional "reject same-distribution" cutoff, but always look
      at the effect size (`ks_statistic`) too — with enough rows, trivially
      small differences become "significant."
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.logger = LoguruLogger()

    def psi(self, expected: np.ndarray, actual: np.ndarray) -> float:
        expected = np.asarray(expected, dtype=float)
        actual = np.asarray(actual, dtype=float)
        expected = expected[~np.isnan(expected)]
        actual = actual[~np.isnan(actual)]

        quantiles = np.linspace(0, 1, self.n_bins + 1)
        bin_edges = np.unique(np.quantile(expected, quantiles))
        if len(bin_edges) < 3:
            # Not enough distinct values to bin meaningfully (e.g. a constant column).
            return 0.0

        expected_counts, _ = np.histogram(expected, bins=bin_edges)
        actual_counts, _ = np.histogram(actual, bins=bin_edges)

        expected_pct = np.clip(expected_counts / max(len(expected), 1), 1e-6, None)
        actual_pct = np.clip(actual_counts / max(len(actual), 1), 1e-6, None)

        return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))

    def ks_test(self, expected: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
        expected = np.asarray(expected, dtype=float)
        actual = np.asarray(actual, dtype=float)
        expected = expected[~np.isnan(expected)]
        actual = actual[~np.isnan(actual)]

        result = ks_2samp(expected, actual)
        return {"ks_statistic": float(result.statistic), "ks_pvalue": float(result.pvalue)}

    def evaluate_column(self, expected: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
        metrics = {"psi": self.psi(expected, actual)}
        metrics.update(self.ks_test(expected, actual))
        return metrics

    def evaluate(
        self,
        expected_df: pd.DataFrame,
        actual_df: pd.DataFrame,
        columns: List[str],
    ) -> pd.DataFrame:
        """Runs `evaluate_column` for every column and returns one row per column."""
        rows = []
        for column in columns:
            metrics = self.evaluate_column(expected_df[column].to_numpy(), actual_df[column].to_numpy())
            metrics["column"] = column
            rows.append(metrics)

        result = pd.DataFrame(rows).set_index("column")[["psi", "ks_statistic", "ks_pvalue"]]

        drifted = result[(result["psi"] > 0.1) | (result["ks_pvalue"] < 0.05)]
        if not drifted.empty:
            self.logger.warning(f"Drift detected on {len(drifted)} column(s): {list(drifted.index)}")

        return result

    def plot_distributions(
        self,
        expected_df: pd.DataFrame,
        actual_df: pd.DataFrame,
        columns: List[str],
        output_path: Union[str, Path],
        expected_label: str = "expected",
        actual_label: str = "actual",
        title: str = "Distribution comparison",
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        n_cols = min(3, len(columns))
        n_rows = -(-len(columns) // n_cols)  # ceil division
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

        for i, column in enumerate(columns):
            ax = axes[i // n_cols][i % n_cols]
            ax.hist(expected_df[column].dropna(), bins=30, alpha=0.5, density=True, label=expected_label)
            ax.hist(actual_df[column].dropna(), bins=30, alpha=0.5, density=True, label=actual_label)
            ax.set_title(column)
            ax.legend()

        for i in range(len(columns), n_rows * n_cols):
            axes[i // n_cols][i % n_cols].axis("off")

        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)

        self.logger.info(f"Distribution comparison saved: {output_path}")
        return output_path
