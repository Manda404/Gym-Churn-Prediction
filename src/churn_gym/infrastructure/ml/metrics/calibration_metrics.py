from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger


class CalibrationMetricsEvaluator:
    """
    Evaluates how well a binary classifier's predicted probabilities are
    calibrated: does a 0.7 predicted probability actually correspond to a
    ~70% observed churn rate?

    Responsibilities:
    - Brier score (mean squared error between predicted probability and the
      true 0/1 outcome — lower is better, 0.0 is perfect)
    - Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
    - Reliability diagram (predicted vs. observed probability per bin)
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.logger = LoguruLogger()

    def brier_score(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        return float(brier_score_loss(y_true, y_proba))

    def expected_calibration_error(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """
        Weighted average, across bins, of |observed frequency - mean predicted
        probability|. Weighted by each bin's share of samples, so sparsely
        populated bins matter less.
        """
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        bin_edges = np.linspace(0.0, 1.0, self.n_bins + 1)

        ece = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            in_bin = self._in_bin(y_proba, lo, hi)
            if not np.any(in_bin):
                continue
            bin_weight = np.mean(in_bin)
            bin_accuracy = np.mean(y_true[in_bin])
            bin_confidence = np.mean(y_proba[in_bin])
            ece += bin_weight * abs(bin_accuracy - bin_confidence)
        return float(ece)

    def maximum_calibration_error(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        bin_edges = np.linspace(0.0, 1.0, self.n_bins + 1)

        gaps = []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            in_bin = self._in_bin(y_proba, lo, hi)
            if not np.any(in_bin):
                continue
            gaps.append(abs(np.mean(y_true[in_bin]) - np.mean(y_proba[in_bin])))
        return float(max(gaps)) if gaps else 0.0

    def evaluate(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        return {
            "brier_score": self.brier_score(y_true, y_proba),
            "expected_calibration_error": self.expected_calibration_error(y_true, y_proba),
            "maximum_calibration_error": self.maximum_calibration_error(y_true, y_proba),
        }

    def plot_reliability_diagram(
        self,
        predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
        output_path: Union[str, Path],
        title: str = "Reliability diagram",
    ) -> Path:
        """
        Plots one calibration curve per entry in `predictions` and saves the
        figure.

        Parameters
        ----------
        predictions : dict mapping a label (e.g. "raw", "platt", "isotonic")
            to a (y_true, y_proba) pair.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")

        for label, (y_true, y_proba) in predictions.items():
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_proba, n_bins=self.n_bins, strategy="uniform"
            )
            ax.plot(mean_predicted_value, fraction_of_positives, marker="o", label=label)

        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency (fraction of positives)")
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)

        self.logger.info(f"Reliability diagram saved: {output_path}")
        return output_path

    @staticmethod
    def _in_bin(y_proba: np.ndarray, lo: float, hi: float) -> np.ndarray:
        # Last bin is closed on both ends so a probability of exactly 1.0 is counted.
        if hi >= 1.0:
            return (y_proba >= lo) & (y_proba <= hi)
        return (y_proba >= lo) & (y_proba < hi)
