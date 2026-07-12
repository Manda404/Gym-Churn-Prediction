from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from sklearn.model_selection import train_test_split

from churn_gym.domain.entities.raw_member_record import RawMemberRecord


@dataclass
class DatasetSplit:
    train: List[RawMemberRecord]
    calibration: List[RawMemberRecord]
    test: List[RawMemberRecord]


class DatasetSplitter:
    """
    Splits raw records into train/calibration/test partitions *before* any
    preprocessing runs — this is the one shared split every notebook and the
    training pipeline should use, instead of each hand-rolling its own
    `train_test_split` call with its own ratios and random state.

    Splitting at the `RawMemberRecord` stage (not after preprocessing) is
    what makes downstream imputation leakage-safe: `RobustPreprocessingPipeline.fit()`
    only ever sees `split.train`, so calibration/test statistics can't leak
    into the values imputed for training rows.

    Set `calibration_size=0.0` for a plain train/test split (e.g. AutoCarver's
    train/dev split) — `split.calibration` will be an empty list.
    """

    def __init__(
        self,
        train_size: float = 0.6,
        calibration_size: float = 0.2,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True,
    ):
        total = train_size + calibration_size + test_size
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train/calibration/test sizes must sum to 1.0, got {total}")
        self.train_size = train_size
        self.calibration_size = calibration_size
        self.test_size = test_size
        self.random_state = random_state
        self.stratify = stratify

    def split(self, raw_records: Sequence[RawMemberRecord]) -> DatasetSplit:
        records = list(raw_records)
        labels = self._labels(records) if self.stratify else None

        train, remainder = train_test_split(
            records,
            train_size=self.train_size,
            random_state=self.random_state,
            stratify=labels,
        )

        if self.calibration_size == 0.0:
            return DatasetSplit(train=train, calibration=[], test=remainder)

        remainder_labels = self._labels(remainder) if self.stratify else None
        relative_calibration_size = self.calibration_size / (self.calibration_size + self.test_size)
        calibration, test = train_test_split(
            remainder,
            train_size=relative_calibration_size,
            random_state=self.random_state,
            stratify=remainder_labels,
        )

        return DatasetSplit(train=train, calibration=calibration, test=test)

    @staticmethod
    def _labels(records: Sequence[RawMemberRecord]) -> List[str]:
        # Stratify on the raw churn string so this can run before any target
        # normalization — falls back to a constant label for records with a
        # missing target (train_test_split can't stratify on NaN).
        return [str(r.churn) if r.churn is not None else "__missing__" for r in records]
