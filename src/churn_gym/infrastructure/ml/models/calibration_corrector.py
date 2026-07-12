from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CalibrationMethod = Literal["platt", "isotonic"]


class ProbabilityCalibrator:
    """
    Post-hoc calibrator: takes a classifier's raw predicted probabilities and
    a held-out calibration set, and learns a correction so probabilities
    better match observed outcome frequencies.

    Operates purely on 1-D probability arrays, not on the underlying model —
    works with any classifier's `predict_proba` output (CatBoost, XGBoost,
    LightGBM, ...) and sidesteps `sklearn.calibration.CalibratedClassifierCV`,
    which requires the wrapped estimator to implement scikit-learn's newer
    `__sklearn_tags__` protocol that CatBoost/XGBoost don't support yet.

    method="platt": fits a 1-D logistic regression on the raw probability
        (Platt scaling) — a smooth, parametric correction, good when the
        miscalibration is a simple over/under-confidence shift. Works with
        small calibration sets.
    method="isotonic": fits a monotonic step function (isotonic regression)
        — more flexible, can fix non-monotonic distortions, but needs more
        calibration data to avoid overfitting (rule of thumb: 100+ samples).
    """

    def __init__(self, method: CalibrationMethod = "platt"):
        if method not in ("platt", "isotonic"):
            raise ValueError(f"Unknown calibration method: {method!r}")
        self.method: CalibrationMethod = method
        self._model: Optional[Union[LogisticRegression, IsotonicRegression]] = None

    def fit(self, y_true: np.ndarray, y_proba_raw: np.ndarray) -> "ProbabilityCalibrator":
        y_true = np.asarray(y_true)
        y_proba_raw = np.asarray(y_proba_raw)

        if self.method == "platt":
            model = LogisticRegression()
            model.fit(y_proba_raw.reshape(-1, 1), y_true)
        else:
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(y_proba_raw, y_true)

        self._model = model
        return self

    def calibrate(self, y_proba_raw: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Calibrator must be fit() before calling calibrate().")

        y_proba_raw = np.asarray(y_proba_raw)
        if self.method == "platt":
            return self._model.predict_proba(y_proba_raw.reshape(-1, 1))[:, 1]
        return self._model.predict(y_proba_raw)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Union[str, Path]) -> "ProbabilityCalibrator":
        return joblib.load(Path(path))
