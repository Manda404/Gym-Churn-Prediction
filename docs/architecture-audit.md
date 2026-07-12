# Architecture & Notebooks Audit — churn_gym_mlops

> Full-repo review conducted 2026-07-12. Every finding below was verified by reading the actual
> source/notebook content and, where relevant, by grepping the whole repo to confirm usage — no
> finding is speculative. This document is the basis for the correction pass that follows it;
> see `### Prioritized Roadmap` at the end for what gets fixed and in what order.

## Executive Summary

The project's per-piece engineering is solid — `CalibrationMetricsEvaluator`, `ProbabilityCalibrator`,
`RobustPreprocessingPipeline`'s imputation, `SyntheticGymChurnGenerator`, `ThresholdService` are all
well-built, single-responsibility components. The problems are **structural**, not algorithmic:

1. **Two confirmed data-leakage bugs** (not stylistic — they change reported numbers): preprocessing
   imputation statistics are fit on the full dataset before any split, and `CatBoostTrainer` evaluates
   on its own training data (`eval_set=pool` where `pool` is the training pool itself). Empirically
   measured: reported AUC 1.0000 (train==eval) vs. 0.9432 (real 80/20 holdout) — a 7.6x logloss gap.
2. **Four different datasets** are in active use across notebooks (`gym_churn.csv` 150 rows,
   `gym_churn_merged.csv` 10,151 rows, `gym_churn_synthetic.csv` 10,001 rows), with **no notebook using
   the merged dataset as the default training source** despite it being the intended primary dataset.
3. **Three competing implementations of `PreprocessingPipeline`** (two of them named identically —
   `BasicPreprocessingPipeline` — in different files), used inconsistently across notebooks, meaning
   training/evaluation/serving don't all preprocess data the same way.
4. **Zero shared abstractions** for train/val/test splitting or drift detection exist in `src/` — every
   notebook re-implements its own split with different ratios (60/20/20 vs 70/30) and no notebook
   compares train vs. test, or original vs. synthetic, distributions.
5. **Config files exist but are mostly unused**: `configs/training.yaml` and `configs/logging.yaml` are
   empty; `configs/inference.yaml` is never loaded by any code; hyperparameters, split ratios, decision
   thresholds, and feature lists are hardcoded in Python/notebooks instead.
6. **A real dead-code footprint**: 11 empty/orphaned files (`features_schema.py`,
   `business_rules_service.py`, `schema_validation_service.py`, `record_mapper.py` + its sole
   implementation, `preprocessing_pipeline_ad.py`, `encoders.py`, `classification_metrics.py`,
   `training_pipeline.py`, `application/dto/`, `xgboost_classifier.py`, `lightgbm_classifier.py`), plus
   an entirely empty `tests/` directory despite `pyproject.toml` being configured for pytest+coverage.
7. **One interface/implementation contract violation**: `ModelPredictor.score()` is declared to return
   `List[Prediction]` but the only implementation returns `list[float]` — it works today only because
   the one caller happens to treat the return value as floats, not because the contract is honored.
8. **A production wiring bug**: `presentation/api/model/retrieval.py` hardcodes the path
   `artifacts/models/catboost_model.cbm`, but `CatBoostTrainer` always saves timestamped filenames
   (`{run_name}_model.cbm`) — nothing in the codebase ever produces a file literally named
   `catboost_model.cbm`, so the API's default model-loading path silently depends on an undocumented
   manual copy/rename step.

None of this requires a rewrite. It requires: separating fit/transform in preprocessing, giving
`CatBoostTrainer` a real held-out eval set, adding one shared splitter and one shared drift evaluator,
consolidating three preprocessing pipelines into one, wiring the config files that already exist, and
deleting the dead files. That work is tracked in the roadmap at the end of this document.

---

## Domain & Application Layer

### File-by-file (domain/entities)

| File | Used by | Problem |
|---|---|---|
| `feature_vector.py` | trainer, predictor, use cases, notebooks | French comments (`# Nouveaux ratios ajoutés...`, `# déviation de l'habitude de visite`, `# kg soulevés / min de workout`) |
| `features_schema.py` | **nobody** | 0 bytes, dead since scaffolding commit `be01a14` |
| `member_record.py` | preprocessing pipelines, use cases | French comment (`# None en inference`); `missing_field_count` is the only field with a default, its meaning depends on which of 3 preprocessing pipelines produced the record |
| `model_artifact.py` | produced by `CatBoostTrainer.train()` | **Write-only**: nothing downstream (`CatBoostPredictor`, `retrieval.py`) ever reads it back — training and inference each derive feature lists from their own hardcoded source instead of sharing this artifact |
| `prediction.py` | `predict.py`, `fastapi_app.py` | French docstring |
| `raw_member_record.py` | loaders, preprocessing pipelines | French comments, informally addressed ("dans **ton** CSV") |

### Domain interfaces — implementation matrix

| Interface | # implementations | Verdict |
|---|---|---|
| `DatasetRepository` | 1 (`PandasCSVLoader`) | Clean |
| `ExperimentTracker` | 1 (`MLflowExperimentTracker`) | Clean, but declared as `Protocol` while every sibling interface uses `ABC` — inconsistent style. Fully French docstrings. `start_run`'s `nested` param exists on the implementation but not on the interface. |
| `FeatureEngineeringPipeline` | 1 (`AdvancedFeatureEngineeringPipeline`) | Clean |
| `Logger` | 1 (`LoguruLogger`) | Implementation is clean, but it's constructed inline inside infra classes (`CatBoostTrainer`, `RobustPreprocessingPipeline`) instead of injected — bypasses the point of having the interface |
| `ModelPredictor` | 1 (`CatBoostPredictor`) | **Contract violation** — interface declares `score() -> List[Prediction]`, implementation returns `list[float]`. Works today only by accident (the one caller iterates the result as floats) |
| `ModelTrainer` | 1 (`CatBoostTrainer`) | Clean; return type `Any` is looser than necessary (`CatBoostTrainer` always returns `ModelArtifact`) |
| `PreprocessingPipeline` | **3** (2 distinct + 1 exact duplicate) | See below — the single biggest structural issue in this layer |
| `RecordMapper` | 1 (`RawToModelRecordMapper`) | **Both interface and implementation are fully dead** — zero callers anywhere; its responsibility is already (differently) handled inline by each preprocessing pipeline |

**The `PreprocessingPipeline` triplication, in detail:**

1. `infrastructure/ml/preprocessing/preprocessing_pipeline.py::BasicPreprocessingPipeline` — no
   imputation, casts `churn` to Python `True`/`False`. Used only by `notebooks/05_evaluate.ipynb`.
2. `infrastructure/ml/preprocessing/preprocessing_pipeline_ad.py::BasicPreprocessingPipeline` — **same
   class name**, near-identical code, casts `churn` to `1`/`0` instead, lowercases gender. Its header
   comment still says `# .../preprocessing_pipeline.py` (copy-paste residue). **Zero callers anywhere.**
3. `infrastructure/ml/preprocessing/robust_preprocessing_pipeline.py::RobustPreprocessingPipeline` —
   median/mode imputation, `missing_field_count` tracking. Used by production (`fastapi_app.py`) and by
   notebooks 02/03/04/08.

Two classes named identically, importable from two different modules, resolving to different behavior
depending on which path you import from — a real footgun, not just untidiness. And `MemberRecord.churn`
is typed `Optional[bool]`, but the pipeline actually used in production/training stores `int`/`NaN` into
it — the type annotation doesn't match what's actually stored.

### Domain services

- `business_rules_service.py`, `schema_validation_service.py` — both 0 bytes, dead since scaffolding.
  Ironically, `business_rules_service.py` is exactly where the hardcoded bucket thresholds currently
  living in `AdvancedFeatureEngineeringPipeline` (age/tenure/visit-frequency cutoffs) belong.
- `threshold_service.py` — the one substantial, working domain service. French docstring/comments,
  including an informal "tu peux ajuster" ("you can adjust it") left in a docstring. Its default
  thresholds (`0.5`, `0.35`, `0.7`) are re-hardcoded identically in `fastapi_app.py:28-33` instead of
  being read from `configs/inference.yaml` (which exists, is loaded by nothing, and holds nothing but
  `model.type: catboost`).

### Application layer

All five core use cases (`load_dataset`, `preprocess_dataset`, `build_features`, `train_model`,
`predict`) are clean, thin, single-purpose delegations — no complaints. Two issues elsewhere:

- `generate_synthetic_dataset.py` / `merge_datasets.py` — French error messages (`"Dataset de référence
  introuvable"`, `"Échec de sauvegarde"`) wrapped in English exception class names
  (`DatasetLoadingError`); both import `infrastructure.*` directly with no domain-level port in between
  (unlike every other use case, which depends on an abstraction) — a Clean Architecture boundary leak.
  Both also hardcode `random_seed: int = 42`, duplicating `configs/synthetic_data.yaml`'s value.
- `application/dto/` — an empty package, no DTO ever defined; API schemas and domain entities are used
  directly instead, so this directory is pure dead scaffolding.

### Missing abstractions (confirmed absent, not just "could be nicer")

- **No train/val/test splitter** anywhere in `src/` (`grep -rn "train_test_split" src/` → zero hits).
  Split logic is copy-pasted independently into `04_train_catboost.ipynb`, `05_evaluate.ipynb`,
  `07_mlflow_logging_sandbox.ipynb`, and `08_autocarver_binning.ipynb` — with **three different ratios**
  (60/20/20 in 04 and 05, 70/30 in 08) and no shared random-state/stratification contract.
- **No drift detection** anywhere (`grep -rin "drift|psi|ks_2samp|kolmogorov" src/` → one incidental
  comment, zero implementations).
- **No leakage guard beyond one comment** — `robust_preprocessing_pipeline.py:78` documents that the
  *target* is never imputed ("that would be leakage"), but the same discipline isn't applied to feature
  imputation statistics, which *are* computed across whatever batch is passed in, split or not.

---

## Infrastructure Layer

### Dead / duplicate code (confirmed via grep, zero callers outside own file)

| File | Size | Status |
|---|---|---|
| `ml/preprocessing/preprocessing_pipeline_ad.py` | 34 lines | Duplicate of `preprocessing_pipeline.py`, unused |
| `ml/models/xgboost_classifier.py` | 0 bytes | Empty stub |
| `ml/models/lightgbm_classifier.py` | 0 bytes | Empty stub |
| `ml/pipeline/training_pipeline.py` (+ its `__init__.py`) | 0 bytes | Empty, orphaned package |
| `ml/preprocessing/encoders.py` | 0 bytes | Empty stub |
| `ml/metrics/classification_metrics.py` | 0 bytes | Empty, sits next to the fully-built `calibration_metrics.py` |
| `ml/mappers/raw_to_model_mapper.py` | — | Implements a dead interface, zero callers |

### Data leakage — confirmed by reading + empirically verified (see next section for numbers)

1. `catboost_classifier.py:98-103` — `model.fit(pool, eval_set=pool, use_best_model=False)`: `eval_set`
   is literally the same `Pool` object used for training. Every "eval"/"learn" metric MLflow logs from
   `CatBoostTrainer` is a training-set metric, not a generalization estimate.
2. `robust_preprocessing_pipeline.py:68-69,138-153` — `_median`/`_mode` are computed over whatever batch
   of raw records is passed to `run()`, with no `fit(train)` / `transform(any)` separation. Every
   notebook calls this pipeline on the **full** dataset before any split exists, so imputed values used
   for training rows are influenced by values from what will become test rows.

### Config hardcoding (infrastructure layer, file:line → value)

| File:Line | Hardcoded value |
|---|---|
| `ml/features/features_selection.py:3-38` | `NUMERICAL_FEATURES` (19), `CATEGORICAL_FEATURES` (7), `ID_COLUMN`, `TARGET_COLUMN` |
| `ml/preprocessing/robust_preprocessing_pipeline.py:56` | `column_drop_threshold: float = 0.4` |
| `ml/features/advanced_feature_engineering.py:39,74` | `30.0` days/month, used twice |
| `ml/features/advanced_feature_engineering.py:120-159` | Age/visit-frequency/tenure/recency bucket cutoffs |
| `ml/features/advanced_feature_engineering.py:165` | Membership-type → months mapping |
| `ml/models/catboost_classifier.py:162` | `top_n: int = 20` for feature-importance plots |
| `data_sources/synthetic_data_generator.py:18-51` | `NUMERIC_BOUNDS`, `MISSING_RATE_COLUMNS`, `COLUMN_ORDER`, jitter scale `0.05` |
| `presentation/api/model/retrieval.py:19` | `"catboost_model.cbm"` — **and this filename is never actually produced by the trainer** (see below) |

### The merged-dataset gap

`PandasCSVLoader` is never pointed at `gym_churn_merged.csv` from anywhere in `src/`. Only
`notebooks/03_feature_engineering.ipynb` reads the merged file; `01` produces it, `02`/`04`/`07`/`08`
all read the tiny 150-row `gym_churn.csv` instead, and `05` reads the pure-synthetic
`gym_churn_synthetic.csv`. The entire synthetic-generation + merge pipeline (`GenerateSyntheticDatasetUseCase`,
`MergeDatasetsUseCase`, `SyntheticGymChurnGenerator`) produces a file that the training and serving code
paths never consume.

### Production wiring bug

`presentation/api/model/retrieval.py:19` hardcodes `models_dir / "catboost_model.cbm"`, but
`CatBoostTrainer.train()` (`catboost_classifier.py:120`) always saves to
`f"{self.run_name.lower()}_model.cbm"` — a timestamped filename like `catb_2026-07-12_15h02m33s225ms_model.cbm`.
**No code path in this repository ever produces a file literally named `catboost_model.cbm`.** The API's
default model-loading path depends on an undocumented manual copy/rename that isn't captured anywhere.

---

## Empirical Leakage & Drift Findings

### Preprocessing leakage — proven, not theoretical

Computed the median of `age` on the full 150-row `gym_churn.csv` vs. an 80%-train-only subset, across 3
random seeds:

| field | median (full) | seed 42 | seed 7 | seed 123 |
|---|---|---|---|---|
| age | 36.00 | 36.00 | **39.00 (diff)** | **37.50 (diff)** |
| avg_calories_burned | 496.00 | **483.50 (diff)** | **483.50 (diff)** | **478.00 (diff)** |
| total_weight_lifted_kg | 9072.50 | **8849.50 (diff)** | 9072.50 | **8915.00 (diff)** |
| visits_per_month | 14.00 | **15.00 (diff)** | 14.00 | 14.00 |

Most field/seed combinations differ — confirming that fitting `RobustPreprocessingPipeline` on the full
dataset (as every current notebook does) leaks test-set values into training-row imputations.

### CatBoostTrainer leakage — quantified

Trained the same config (`iterations=300, learning_rate=0.01, depth=6`) two ways on `gym_churn.csv`:

| Scenario | AUC | Logloss |
|---|---|---|
| A — current behavior (eval_set == train pool) | **1.0000** | 0.0356 |
| B — real 80/20 stratified holdout | **0.9432** | **0.2705** (7.6x worse) |

Every MLflow-logged "eval" metric from the current trainer is a training-set metric in disguise.

### Dataset drift: original vs. merged — confirmed absent (by construction)

KS-test + PSI on all 5 shared numeric columns between `gym_churn.csv` (150 rows) and
`gym_churn_merged.csv` (10,150 rows): all KS p-values ≈ 1.0, all PSI ≪ 0.1 — no meaningful drift.
Churn rate: 26.00% vs. 25.54%. This is expected, not a discovery of robustness: the synthetic generator
bootstraps directly from the original 150-row empirical distribution with light Gaussian jitter, so
near-identical distributions are guaranteed by construction — this check validates the generator does
what it was built to do, but says nothing about drift against real future data.

### No drift tooling exists

`grep -rin "drift|PSI|population_stability|ks_2samp|kolmogorov"` across the entire repo returns one
incidental code comment and zero implementations.

---

## Notebooks Audit

### Per-notebook summary

| Notebook | Dataset used | Pipeline used | Verdict |
|---|---|---|---|
| `00_sanity_check` | none (infra only) | — | Clean; 2 minor dead cells (leftover debug + redundant model-reload) |
| `01_load_and_validate` | `gym_churn.csv` → produces merged/synthetic | — | Best-practice use-case delegation; but its output is an "island" — no other notebook re-triggers it, no freshness check |
| `02_preprocess` | `gym_churn.csv` (150 rows) | `RobustPreprocessingPipeline` | Declares itself "source of truth" but reads the tiny dataset, not the merged one it should be canonical for; persists nothing for downstream notebooks to reuse |
| `03_feature_engineering` | `gym_churn_merged.csv` (10,151 rows) | `RobustPreprocessingPipeline` | **The only notebook using the merged dataset correctly.** Re-derives preprocessing from scratch instead of reusing 02's artifact (none exists to reuse) |
| `04_train_catboost` | `gym_churn.csv` (150 rows) | `RobustPreprocessingPipeline` | Main pipeline delegates properly to use cases; but its *own* calibration section reimplements CatBoost training inline with a hand-rolled split, duplicating logic that belongs in `CatBoostTrainer` |
| `05_evaluate` | `gym_churn_synthetic.csv` (10,001 rows, pure synthetic) | `BasicPreprocessingPipeline` (!) | **Preprocessing pipeline diverges from every other notebook** — no imputation, no `missing_field_count`, silently building a different feature semantics than 02/03/04/08. Also reimplements CatBoost training from scratch a third time |
| `07_mlflow_logging_sandbox` | `gym_churn.csv` (deliberately, self-documented) | raw library calls (deliberately) | Correctly scoped as an infra-only test harness; no complaints |
| `08_autocarver_binning` | `gym_churn.csv` (150 rows) | `RobustPreprocessingPipeline` | Self-admittedly data-starved ("AutoCarver will honestly refuse to carve `gender`") — the exact problem the merged dataset would fix, sitting unused in the same repo |

### Cross-cutting findings

- **Dataset fragmentation**: 4 different CSV files used as "the" dataset depending on which notebook you
  open, with no single notebook treating the merged file as default.
- **Preprocessing pipeline divergence**: `05_evaluate.ipynb` alone uses `BasicPreprocessingPipeline`,
  producing evaluation numbers whose feature semantics don't match training's.
- **No shared train/test split**: four different splits (60/20/20 ×2, 70/30, none at all) across four
  notebooks, no persisted holdout set any notebook can reuse.
- **Training logic triplicated**: `04`'s calibration section, `05`, and (differently) `08` each
  hand-roll "train a CatBoost model then split for evaluation" instead of reusing one shared path.
- **No drift/distribution analysis anywhere**, despite two places explicitly flagging the need in their
  own prose and never acting on it (03's cell 12 markdown, 01's "statistically similar" claim).

### Proposed Notebook Sequence

> **Status: implemented, with one deviation.** See "Prioritized Roadmap" → item 10 below for what
> actually shipped — the resequencing (00 through 08, AutoCarver moved before training, inference filled
> in) happened as proposed; the 03→"EDA notebook" + "feature-engineering notebook" split did not, for the
> reason explained there.

1. **00 — Sanity check** (infra smoke test — unchanged, minor cleanup)
2. **01 — Load, validate, and merge datasets** (add real schema checks + an original-vs-synthetic
   distribution comparison before trusting the merge)
3. **02 — Preprocessing (source of truth)** — switch input to the merged dataset, perform the
   train/val/test split *here* (persist it), fit imputation on train only
4. **03 — EDA & drift analysis** — split out of the current 03; dedicated to descriptive stats +
   train-vs-test and original-vs-synthetic distribution comparisons (currently missing everywhere)
5. **04 — Feature engineering** — current 03's `AdvancedFeatureEngineeringPipeline` content, operating
   on 02's persisted split
6. **05 — Feature selection / supervised binning (AutoCarver)** — current 08, moved earlier and
   pointed at the merged dataset via 02's split
7. **06 — Model training** — current 04's core block, with `CatBoostTrainer` fixed to take a real
   holdout eval set
8. **07 — Evaluation & calibration** — merge current 04's calibration section with current 05 (today
   they duplicate the same work on different, uncoordinated datasets); load 06's trained artifact
   instead of retraining a third time
9. **08 — MLflow logging sandbox** — current 07, unchanged; could even run right after 00 since it has
   no data-pipeline dependencies
10. **09 — Inference** — currently empty; implement the full `PredictUseCase` path end to end

---

## Configuration Management Audit

### `configs/` inventory

| File | Content | Loaded by |
|---|---|---|
| `configs/inference.yaml` | `model.type: catboost` | **nobody** |
| `configs/logging.yaml` | empty | **nobody** |
| `configs/paths.yaml` | `paths.{data_raw_dir,models_dir,reports_dir,logger_dir}` | 6 call sites — the one config file actually used consistently |
| `configs/synthetic_data.yaml` | `synthetic.{n_rows,random_seed,source_filename,synthetic_filename,merged_filename}` | notebook 01, `scripts/generate_synthetic_dataset.py` only — never from `src/` |
| `configs/training.yaml` | empty | **nobody** |

Of 9 notebooks, only 2 use `paths.yaml` correctly for data loading, and even those hardcode the raw CSV
filename in one cell while correctly loading paths in another — evidence the convention is known and
partially applied, not unknown.

### Proposed YAML schema (implemented in the correction pass)

```yaml
# configs/training.yaml
catboost:
  iterations: 300
  learning_rate: 0.01
  depth: 6
  loss_function: Logloss
  eval_metric: Logloss
  random_seed: 42
  verbose: false

split:
  train_size: 0.6
  calibration_size: 0.2
  test_size: 0.2
  random_state: 42
  stratify: true

calibration:
  n_bins: 5
  method: platt

preprocessing:
  column_drop_threshold: 0.4
```

```yaml
# configs/thresholds.yaml
decision:
  threshold: 0.5
  medium_risk: 0.35
  high_risk: 0.7
```

```yaml
# configs/features.yaml
target_column: churn
id_column: member_id
numerical_features: [age, avg_workout_duration_min, avg_calories_burned, total_weight_lifted_kg,
  visits_per_month, tenure_days, days_since_last_visit, calories_per_minute, weight_per_visit,
  attendance_rate, recency_frequency_score, weight_intensity, membership_age_days, inactivity_ratio,
  expected_visit_interval_days, monthly_training_minutes, monthly_calorie_load,
  membership_commitment_months, missing_profile_count]
categorical_features: [gender, membership_type, favorite_exercise, visit_recency_bucket, tenure_bucket,
  age_group, visit_frequency_bucket]
```

```yaml
# configs/mlflow.yaml
experiments:
  production: churn_gym
  sandbox_test: test_log
```

```yaml
# configs/paths.yaml (extended)
paths:
  data_raw_dir: data
  models_dir: artifacts/models
  reports_dir: artifacts/reports
  logger_dir: logs
data_files:
  raw_filename: gym_churn.csv
  synthetic_filename: gym_churn_synthetic.csv
  merged_filename: gym_churn_merged.csv
```

---

## Dead Code Inventory

Confirmed via `grep` (zero references outside the file's own definition):

- `src/churn_gym/domain/entities/features_schema.py` (0 bytes)
- `src/churn_gym/domain/services/business_rules_service.py` (0 bytes)
- `src/churn_gym/domain/services/schema_validation_service.py` (0 bytes)
- `src/churn_gym/domain/interfaces/record_mapper.py` + `src/churn_gym/infrastructure/ml/mappers/raw_to_model_mapper.py`
- `src/churn_gym/infrastructure/ml/preprocessing/preprocessing_pipeline_ad.py`
- `src/churn_gym/infrastructure/ml/preprocessing/encoders.py`
- `src/churn_gym/infrastructure/ml/metrics/classification_metrics.py`
- `src/churn_gym/infrastructure/ml/pipeline/` (whole package, both files 0 bytes)
- `src/churn_gym/application/dto/` (empty package)
- `src/churn_gym/infrastructure/ml/models/xgboost_classifier.py` (0 bytes)
- `src/churn_gym/infrastructure/ml/models/lightgbm_classifier.py` (0 bytes)
- `configs/training.yaml`, `configs/logging.yaml` (0 bytes, about to be populated instead of deleted)
- `tests/` — `application/`, `domain/`, `e2e/`, `infrastructure/` subdirectories exist but contain zero
  files. `pyproject.toml` is configured for `pytest --cov=churn_gym` but would currently collect 0 tests.

---

## Prioritized Roadmap

**P0 — Correctness bugs (change reported numbers, not just structure) — DONE**
1. ✅ Split `RobustPreprocessingPipeline` into `fit(train)` / `transform(data)`. Verified: the median of
   `age` now comes only from the train split, and `presentation/api/fastapi_app.py` loads the pipeline
   *fitted during training* (persisted as `{run_name}_preprocessing.joblib`) instead of fitting fresh on
   each live request.
2. ✅ Added `DatasetSplitter` (`infrastructure/ml/preprocessing/dataset_splitter.py`, stratified,
   config-driven via `configs/training.yaml`'s `split:` section) and gave `CatBoostTrainer.train()` a
   required `eval_features` argument — `eval_set=pool` is no longer possible. Measured holdout AUC on
   the merged dataset: 0.9960 (real generalization estimate, not the training-set score).
3. ✅ Fixed `ModelPredictor` to declare `List[float]`, matching `CatBoostPredictor`'s actual behavior.
4. ✅ Fixed `retrieval.py` to resolve the latest model by modification time (not filename sort — a
   leftover legacy `catboost_model.cbm` from Dec 2025, trained on an old 17-feature schema, was silently
   winning the old lexicographic sort and breaking every prediction; that file has been removed).

**P1 — Structural consolidation — DONE**
5. ✅ Deleted the 11 dead files/packages; consolidated the 3 `PreprocessingPipeline` implementations
   (`BasicPreprocessingPipeline` ×2 + `RobustPreprocessingPipeline`) down to 1.
6. ✅ Populated `configs/training.yaml` (CatBoost hyperparameters, split ratios, calibration bins,
   preprocessing threshold), added `configs/features.yaml` (feature lists — `features_selection.py` now
   loads from it instead of hardcoding), extended `configs/inference.yaml` with decision thresholds
   (`ThresholdService`/`fastapi_app.py` now read from it), added `configs/mlflow.yaml` (experiment
   names). `notebooks/04_train_catboost.ipynb` and `00_sanity_check.ipynb` load all of the above instead
   of inlining literals.
7. ✅ Switched notebooks 01/02/04/08 to the merged dataset (10,150 rows); fixed 05 to use
   `RobustPreprocessingPipeline` with a proper pre-preprocessing split. Concrete effect measured in 08:
   AutoCarver used to reject `gender` for lack of data on the 150-row original — on the merged dataset it
   carves successfully.
8. ✅ Added `DriftMetricsEvaluator` (PSI + KS-test, `infrastructure/ml/metrics/drift_metrics.py`)
   mirroring `CalibrationMetricsEvaluator`'s shape; wired into `01_load_and_validate.ipynb` to validate
   the synthetic generator's "statistically similar" claim (confirmed: PSI ≈ 0.005, KS p-value ≈ 1.0 on
   every numeric column — no drift, as expected by construction).

**P2 — Notebook resequencing + coverage — DONE (follow-up pass)**
10. ✅ Renumbered notebooks into the sequence every notebook's own text now describes: `00` sanity/MLflow
    connectivity → `01` load+validate+merge+**drift check** → `02` preprocess → `03` feature engineering
    (+ EDA on raw and engineered features, kept as one coherent notebook rather than force-split — see
    "Note on the EDA split" below) → `04` AutoCarver binning (moved from `08` — feature
    selection/binning logically precedes final training) → `05` train CatBoost + calibration (moved from
    `04`) → `06` evaluate (moved from `05`) → `07` **local inference** (was an empty 0-byte file) →
    `08` MLflow logging sandbox (moved from `07`, kept last as a standalone infra deep-dive with no
    pipeline dependents). All internal cross-references between notebooks (e.g. "see notebooks/0X_...")
    were updated to match; every renamed/rewritten notebook was re-executed end to end with zero errors.
11. ✅ Closed two real coverage gaps found while re-auditing which `src/` components no notebook
    exercised: `get_fitted_preprocessing_pipeline()` (used only by `fastapi_app.py`, never demonstrated
    standalone) and the FastAPI app itself (`app_factory.py` + `fastapi_app.py`'s routes — every other
    notebook calls the underlying use cases directly, never the actual HTTP layer). `07_inference_local.ipynb`
    now loads the trained model + fitted preprocessing pipeline, runs `PredictUseCase` directly on new
    (never-trained-on) records, separately drives the same records through `TestClient` against the real
    `/health` and `/predict` routes, and cross-checks that both paths agree bit-for-bit — confirmed `OK`
    on all 3 test records. Also found and deleted one more dead file in this pass:
    `infrastructure/utils/logger.py`, an unused duplicate of `infrastructure/logging/config.py` with a
    hardcoded log path instead of the config-driven one.

**Note on the EDA split:** the original plan (see the "Proposed Notebook Sequence" section above) called
for splitting `03_feature_engineering.ipynb` into a separate EDA notebook and a feature-engineering
notebook. Re-reading the actual notebook content, it's a single coherent narrative (raw-data EDA →
feature catalogue → pipeline execution → contract validation → engineered-feature EDA against churn) —
splitting it would have meant either duplicating the load→preprocess→build-features pipeline call in two
notebooks, or leaving one half thin. Kept as one notebook; still exactly one clear objective ("build and
validate the engineered features"), just with the EDA that motivates each feature inline rather than in
a separate file.

**P3 — Polish — NOT DONE YET (next steps)**
12. Translate remaining French domain/infra docstrings and error messages to English
    (`threshold_service.py` was fixed in passing; `experiment_tracker.py`, `mlflow_tracker.py`,
    `mlflow_setup.py`, `merge_datasets.py`, `generate_synthetic_dataset.py`, `app_factory.py` still have
    French text).
14. Prune the never-raised exception classes in `infrastructure/utils/exceptions.py` (e.g.
    `ChurnGymError` itself, `LoggerInitializationError`, `ModelTrainingError`, `PredictionServiceError`
    — about 10 of the 16 declared exception types are never actually raised anywhere).

**P5 — Test suite + CI — DONE**
16. ✅ Added a 109-test suite under `tests/` (unit: `domain/`, `application/`, `infrastructure/`,
    `presentation/`; integration: `e2e/`) covering the P0 leakage fixes (`DatasetSplitter`,
    `RobustPreprocessingPipeline`'s train-stats-not-test's-own guarantee, `CatBoostTrainer`'s required
    held-out eval set), the calibration/drift metrics, the real-time traffic simulator (including the
    NaN-to-JSON-null regression), `_latest_by_mtime`'s stale-model-file fix, and full end-to-end coverage
    of both FastAPI apps (batch `/predict` and real-time `/predict/realtime`) against a tiny, really-trained
    CatBoost model. Writing the e2e batch-API test surfaced one more real bug: `CatBoostPredictor.score([])`
    crashed with a pandas `KeyError` instead of returning `[]` — fixed at the source.
17. ✅ Found and fixed a release blocker while wiring up CI: `.gitignore` excluded the entire `tests/`
    directory, `src/churn_gym/presentation/api/` (the batch API), and `poetry.lock` — none of them were
    ever tracked by git. Left as-is, the new test suite and the batch API itself would never have reached
    a pushed branch or CI. Removed those three ignores; kept (and slightly widened) ignores for
    `catboost_info/`, `.coverage`, `.pytest_cache/`, and `htmlcov/`.
18. ✅ Added `.github/workflows/ci.yml`: triggers on `push` to every branch (`branches: ["**"]`, not just
    `main`) and on `pull_request`, installs via Poetry, runs `ruff check` as a lint gate, then
    `pytest --cov`. No notebook execution in CI — the suite is fully hermetic (synthetic in-memory fixtures,
    a temp "repo root" for the e2e training run) and never touches the real `data/`/`artifacts/` directories.

**P4 — Merged dataset everywhere — DONE (second follow-up pass)**
15. ✅ `08_mlflow_logging_sandbox.ipynb` was the one remaining notebook still reading the raw 149-row
    `gym_churn.csv` (deliberately, for speed, at the time it was written) — switched to
    `gym_churn_merged.csv` (10,150 rows) for consistency with every other notebook, re-verified clean
    (no new warnings from the larger dataset). `01_load_and_validate.ipynb` still reads
    `gym_churn.csv`/`gym_churn_synthetic.csv`, but only because it is the notebook that *produces*
    `gym_churn_merged.csv` in the first place (source for synthetic generation, and both files needed for
    the drift comparison) — every notebook downstream of it now reads the merged file exclusively; the
    original and pure-synthetic CSVs are intermediate artifacts, not a training/eval/test source anywhere
    else in the project.
