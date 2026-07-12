# src/churn_gym/application/use_cases/generate_synthetic_dataset.py
from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from churn_gym.infrastructure.data_sources.synthetic_data_generator import (
    SyntheticGymChurnGenerator,
)
from churn_gym.infrastructure.utils.exceptions import DatasetLoadingError, DatasetSavingError


class GenerateSyntheticDatasetUseCase:
    """Fits a synthetic generator on the reference CSV and writes n synthetic rows to disk."""

    def __init__(
        self,
        reference_csv_path: Union[str, Path],
        output_csv_path: Union[str, Path],
        random_seed: int = 42,
    ) -> None:
        self.reference_csv_path = Path(reference_csv_path)
        self.output_csv_path = Path(output_csv_path)
        self.random_seed = random_seed

    def execute(self, n_rows: int) -> pd.DataFrame:
        if not self.reference_csv_path.exists():
            raise DatasetLoadingError(f"Dataset de référence introuvable: {self.reference_csv_path}")

        reference_df = pd.read_csv(self.reference_csv_path)
        generator = SyntheticGymChurnGenerator(reference_df, random_seed=self.random_seed)
        synthetic_df = generator.generate(n_rows)

        try:
            self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
            synthetic_df.to_csv(self.output_csv_path, index=False)
        except OSError as e:
            raise DatasetSavingError(f"Échec de sauvegarde: {self.output_csv_path}") from e

        return synthetic_df
