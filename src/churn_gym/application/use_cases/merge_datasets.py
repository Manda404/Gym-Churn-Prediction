# src/churn_gym/application/use_cases/merge_datasets.py
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from churn_gym.infrastructure.utils.exceptions import DatasetLoadingError, DatasetSavingError


class MergeDatasetsUseCase:
    """Concatenates the original and synthetic datasets, shuffles them, and saves the result."""

    def __init__(
        self,
        original_csv_path: Union[str, Path],
        synthetic_csv_path: Union[str, Path],
        output_csv_path: Union[str, Path],
        random_seed: int = 42,
    ) -> None:
        self.original_csv_path = Path(original_csv_path)
        self.synthetic_csv_path = Path(synthetic_csv_path)
        self.output_csv_path = Path(output_csv_path)
        self.random_seed = random_seed

    def execute(self) -> pd.DataFrame:
        for path in (self.original_csv_path, self.synthetic_csv_path):
            if not path.exists():
                raise DatasetLoadingError(f"Dataset introuvable: {path}")

        original_df = pd.read_csv(self.original_csv_path)
        synthetic_df = pd.read_csv(self.synthetic_csv_path)

        merged_df = pd.concat([original_df, synthetic_df], ignore_index=True)
        merged_df = merged_df.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)
        merged_df["Member_ID"] = np.arange(1, len(merged_df) + 1)

        try:
            self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
            merged_df.to_csv(self.output_csv_path, index=False)
        except OSError as e:
            raise DatasetSavingError(f"Échec de sauvegarde: {self.output_csv_path}") from e

        return merged_df
