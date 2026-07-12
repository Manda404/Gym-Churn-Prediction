#!/usr/bin/env python
"""
Generates a synthetic gym-churn dataset and merges it with the original one.

Reads `n_rows` (default 10000) and file names from configs/synthetic_data.yaml.
Writes 3 files into the same folder as the original dataset (configs/paths.yaml
-> paths.data_raw_dir):
    - gym_churn.csv            (untouched original)
    - gym_churn_synthetic.csv  (newly generated synthetic rows)
    - gym_churn_merged.csv     (original + synthetic, shuffled)

Usage:
    poetry run python scripts/generate_synthetic_dataset.py [--n-rows N]
"""
from __future__ import annotations

import argparse

from churn_gym.application.use_cases.generate_synthetic_dataset import (
    GenerateSyntheticDatasetUseCase,
)
from churn_gym.application.use_cases.merge_datasets import MergeDatasetsUseCase
from churn_gym.infrastructure.utils.config_loader import load_yaml_config
from churn_gym.infrastructure.utils.root_finder import get_repository_root


def main() -> None:
    root = get_repository_root()
    paths_cfg = load_yaml_config(root / "configs" / "paths.yaml")["paths"]
    synthetic_cfg = load_yaml_config(root / "configs" / "synthetic_data.yaml")["synthetic"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-rows", type=int, default=synthetic_cfg["n_rows"])
    args = parser.parse_args()

    data_dir = root / paths_cfg["data_raw_dir"]
    original_path = data_dir / synthetic_cfg["source_filename"]
    synthetic_path = data_dir / synthetic_cfg["synthetic_filename"]
    merged_path = data_dir / synthetic_cfg["merged_filename"]

    generate_uc = GenerateSyntheticDatasetUseCase(
        reference_csv_path=original_path,
        output_csv_path=synthetic_path,
        random_seed=synthetic_cfg["random_seed"],
    )
    synthetic_df = generate_uc.execute(n_rows=args.n_rows)
    print(f"Synthetic dataset: {len(synthetic_df)} rows -> {synthetic_path}")

    merge_uc = MergeDatasetsUseCase(
        original_csv_path=original_path,
        synthetic_csv_path=synthetic_path,
        output_csv_path=merged_path,
        random_seed=synthetic_cfg["random_seed"],
    )
    merged_df = merge_uc.execute()
    print(f"Merged dataset: {len(merged_df)} rows -> {merged_path}")


if __name__ == "__main__":
    main()
