# src/churn_gym/infrastructure/data_sources/synthetic_data_generator.py
"""
Infrastructure adapter: fits lightweight statistics from a reference
gym-churn DataFrame (empirical distributions, per-Churn-group bootstrap
pools, missing-value rates, text patterns) and samples new synthetic rows
that reproduce them, including the Churn / Visits_Per_Month correlation
observed in the original data.
"""
from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
import pandas as pd

# bounds used to clip jittered numeric samples to plausible values
NUMERIC_BOUNDS = {
    "Age": (18, 65),
    "Avg_Workout_Duration_Min": (10, 150),
    "Avg_Calories_Burned": (100, 1000),
    "Total_Weight_Lifted_kg": (0, 25000),
    "Visits_Per_Month": (1, 30),
}

MISSING_RATE_COLUMNS = [
    "Name",
    "Age",
    "Join_Date",
    "Avg_Calories_Burned",
    "Total_Weight_Lifted_kg",
    "Visits_Per_Month",
]

COLUMN_ORDER = [
    "Member_ID",
    "Name",
    "Age",
    "Gender",
    "Address",
    "Phone_Number",
    "Membership_Type",
    "Join_Date",
    "Last_Visit_Date",
    "Favorite_Exercise",
    "Avg_Workout_Duration_Min",
    "Avg_Calories_Burned",
    "Total_Weight_Lifted_kg",
    "Visits_Per_Month",
    "Churn",
]


class SyntheticGymChurnGenerator:
    """
    Bootstrap + jitter generator: numeric features are resampled from the
    real values observed for the same Churn group and perturbed with small
    Gaussian noise, categorical features follow the empirical distribution,
    and missingness is reproduced at the same rate per column.
    """

    def __init__(self, reference_df: pd.DataFrame, random_seed: int = 42) -> None:
        self.reference_df = reference_df.copy()
        self.rng = np.random.default_rng(random_seed)
        self._fit()

    def _fit(self) -> None:
        df = self.reference_df

        self.churn_probs = df["Churn"].value_counts(normalize=True)
        self.gender_probs = df["Gender"].value_counts(normalize=True)
        self.exercise_probs = df["Favorite_Exercise"].value_counts(normalize=True)
        self.membership_probs_by_churn = {
            churn: sub["Membership_Type"].value_counts(normalize=True)
            for churn, sub in df.groupby("Churn")
        }

        self.numeric_by_churn: Dict[str, Dict[str, np.ndarray]] = {
            churn: {col: sub[col].dropna().to_numpy() for col in NUMERIC_BOUNDS}
            for churn, sub in df.groupby("Churn")
        }
        self.numeric_std = {col: float(df[col].std(skipna=True) or 0.0) for col in NUMERIC_BOUNDS}

        self.missing_rates = {col: float(df[col].isna().mean()) for col in MISSING_RATE_COLUMNS}

        join_dates = pd.to_datetime(df["Join_Date"])
        tenure_days = (pd.to_datetime(df["Last_Visit_Date"]) - join_dates).dt.days.dropna()
        self.tenure_by_churn = {
            churn: sub.to_numpy()
            for churn, sub in tenure_days.groupby(df.loc[tenure_days.index, "Churn"])
        }
        self.join_date_min = join_dates.min()
        self.join_date_max = join_dates.max()

        names = df["Name"].dropna().tolist()
        self.name_tokens = self._extract_name_tokens(names)
        self.multi_word_name_ratio = float(np.mean([len(n.split()) > 1 for n in names])) if names else 0.0

        self.max_member_id = int(df["Member_ID"].max())

    @staticmethod
    def _extract_name_tokens(names: List[str]) -> List[str]:
        tokens: List[str] = []
        for name in names:
            tokens.extend(re.findall(r"[A-Za-zÀ-ÿ.'-]+", name))
        return tokens or ["Member"]

    def _sample_numeric(self, churn: str, col: str, n: int) -> np.ndarray:
        pool = self.numeric_by_churn.get(churn, {}).get(col)
        if pool is None or len(pool) == 0:
            pool = self.reference_df[col].dropna().to_numpy()
        base = self.rng.choice(pool, size=n, replace=True)
        noise = self.rng.normal(0, 0.05 * self.numeric_std[col], size=n)
        low, high = NUMERIC_BOUNDS[col]
        return np.clip(base + noise, low, high)

    def _sample_names(self, n: int) -> List[str]:
        names = []
        for _ in range(n):
            if self.rng.random() < self.multi_word_name_ratio:
                first, last = self.rng.choice(self.name_tokens, size=2, replace=True)
                names.append(f"{first} {last}")
            else:
                names.append(str(self.rng.choice(self.name_tokens)))
        return names

    def _sample_join_dates(self, n: int) -> pd.DatetimeIndex:
        span_days = max((self.join_date_max - self.join_date_min).days, 1)
        offsets = self.rng.integers(0, span_days + 1, size=n)
        return self.join_date_min + pd.to_timedelta(offsets, unit="D")

    def _sample_tenure(self, churn: np.ndarray) -> np.ndarray:
        tenure = np.zeros(len(churn), dtype=float)
        for label, pool in self.tenure_by_churn.items():
            mask = churn == label
            if not mask.any() or len(pool) == 0:
                continue
            sampled = self.rng.choice(pool, size=int(mask.sum()), replace=True)
            jitter = self.rng.normal(0, 0.1 * (pool.std() or 1.0), size=int(mask.sum()))
            tenure[mask] = np.clip(sampled + jitter, 0, None)
        return np.round(tenure).astype(int)

    def _apply_missing(self, series: pd.Series, rate: float) -> pd.Series:
        if rate <= 0:
            return series
        series = series.copy()
        mask = self.rng.random(len(series)) < rate
        series[mask] = np.nan
        return series

    def generate(self, n_rows: int) -> pd.DataFrame:
        churn = self.rng.choice(self.churn_probs.index, size=n_rows, p=self.churn_probs.to_numpy())

        data: Dict[str, np.ndarray] = {"Churn": churn}
        data["Gender"] = self.rng.choice(self.gender_probs.index, size=n_rows, p=self.gender_probs.to_numpy())
        data["Favorite_Exercise"] = self.rng.choice(
            self.exercise_probs.index, size=n_rows, p=self.exercise_probs.to_numpy()
        )

        membership = np.empty(n_rows, dtype=object)
        for label, probs in self.membership_probs_by_churn.items():
            mask = churn == label
            membership[mask] = self.rng.choice(probs.index, size=int(mask.sum()), p=probs.to_numpy())
        data["Membership_Type"] = membership

        for col in NUMERIC_BOUNDS:
            values = np.empty(n_rows, dtype=float)
            for label in self.numeric_by_churn:
                mask = churn == label
                if mask.any():
                    values[mask] = self._sample_numeric(label, col, int(mask.sum()))
            data[col] = values

        join_dates = self._sample_join_dates(n_rows)
        tenure_days = self._sample_tenure(churn)
        last_visit_dates = join_dates + pd.to_timedelta(tenure_days, unit="D")

        df = pd.DataFrame(data)
        df["Join_Date"] = join_dates.strftime("%Y-%m-%d")
        df["Last_Visit_Date"] = last_visit_dates.strftime("%Y-%m-%d")
        df["Name"] = self._sample_names(n_rows)
        df["Address"] = [
            f"Street {s}, City {c}"
            for s, c in zip(self.rng.integers(1, 201, size=n_rows), self.rng.integers(1, 51, size=n_rows))
        ]
        df["Phone_Number"] = [
            f"03{d}-{p:08d}"
            for d, p in zip(self.rng.integers(0, 10, size=n_rows), self.rng.integers(0, 100_000_000, size=n_rows))
        ]
        df["Member_ID"] = np.arange(self.max_member_id + 1, self.max_member_id + 1 + n_rows)

        # the reference dataset stores every numeric feature as a whole number
        # (e.g. 19.0, 436.0) - round to match, keeping float dtype where NaNs exist
        for col in NUMERIC_BOUNDS:
            df[col] = df[col].round(0)

        for col in MISSING_RATE_COLUMNS:
            df[col] = self._apply_missing(df[col], self.missing_rates[col])

        df["Avg_Workout_Duration_Min"] = df["Avg_Workout_Duration_Min"].astype(int)

        return df[COLUMN_ORDER]
