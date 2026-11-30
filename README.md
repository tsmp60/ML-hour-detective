# ML — Hour Detective

A CPU-only Haggle submission for predicting `hours_spent` from the supplied
`train.csv`. It does not access the internet or require pretrained model files.

## Installation

Use Python 3.10 or newer (64-bit recommended). From the project directory:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python check_environment.py
```

The requirements file lists every direct runtime dependency used by the
project: NumPy, pandas, SciPy, scikit-learn, LightGBM and CatBoost. XGBoost is
not used by the current model and is not installed.

## Submission

Place Haggle's `train.csv` and `test.csv` beside these files, then run:

```bash
python predict.py
```

The script writes `predictions.csv` with exactly `project_id,hours_spent`, in
the same row order as `test.csv`. It uses at most two CPU threads and has a
540-second model-start safety guard to leave a 60-second margin under the
10-minute competition limit.

## Current model

All regressors predict in `log1p(hours_spent)` space. The production predictor
first removes constant columns, exact duplicate columns and redundant
`__log1p` copies from the engineered tree feature matrix. The schema cleanup
is learned from training data only and is applied identically to validation or
test features. CatBoost retains native categorical handling.

The final prediction pipeline is:

1. **Global base ensemble:** 25% CatBoost (1,177 iterations) and 75%
   three-seed LightGBM (500 iterations each for seeds 42, 2027 and 2028).
2. **Three-expert LightGBM mixture:** blended 50/50 with the base ensemble. A
   classifier estimates `<10`, `10–<30` and `>=30` hour probabilities; three
   regressors produce continuous log-hour predictions.
3. **KNN member:** 5% blend, 8 distance-weighted neighbors, 15 selected numeric
   features and 7 categorical features.
4. **Category specialists:** 15% blend only for `game`, `app`, `website` and
   `tool` rows. A separate 500-iteration LightGBM model is trained within each
   category. `bot`, `other`, missing and unknown categories keep the global
   prediction.

The LightGBM path uses 11 inner-fold, group-safe smoothed target-mean features
(alpha 300). Project IDs and target-derived columns (`hours_spent`,
`log_hours`, `hours_bucket`) are not model inputs. Expert bucket labels are
created from training `hours_spent` only. Predictions are clipped to the
competition's documented 140.7-hour target cap.

The category specialists are intentionally conservative: their 15% blend
improved two independent grouped CV comparisons and the same separate
678-row holdout, but the gain is about 0.001 RMSLE locally, not enough to
promise a leaderboard score.

## Measured validation

| Validation | Global model | With category specialists |
|---|---:|---:|
| Integrated 5-fold grouped OOF, seed 42 | 0.651534 | **0.651243** |
| Separate 5-fold grouped OOF, seed 2027 | 0.654818 | **0.654173** |
| Same 678-row group holdout | 0.6565 | **0.6555** |

The integrated seed-42 OOF numbers were pooled from all five completed
isolated fold workers. The main `train.py` orchestration timed out in the
build sandbox while starting fold 2; the workers were run separately and
all five produced valid outputs. The separate seed-2027 comparison was also
completed with independent grouped folds. The holdout numbers were measured
by `test_submission.py` using the same split, first with category specialists
disabled and then enabled.

The user-reported public leaderboard score is 0.7464. These local scores are
not leaderboard scores. The exact hidden-set reason for the gap cannot be
known without hidden labels. The cohort stress test in `ROOT_CAUSE_REPORT.md`
shows that the model can struggle badly when an entire category/language is
absent from training; the hidden set's exact cohort composition is unknown.

## Local commands

```bash
python check_environment.py
python test_submission.py
python train.py --repeats 1 --details
```

`test_submission.py` exercises `predict.py` on a group-aware holdout and checks
all output and leakage requirements. The latest run with specialists enabled
passed 8/8 checks in 24.9 seconds, with local RMSLE 0.6555. The same test with
specialists disabled also passed and scored 0.6565. `train.py` runs development
cross-validation; it is not called by Haggle during prediction.

## Important files

- `predict.py` — Haggle entry point.
- `models.py`, `knn_model.py`, `config.py`, `model_config.json` — model factories
  and model settings.
- `features.py`, `data_utils.py`, `target_encoding.py` — feature engineering,
  input validation and leakage-safe target encoding.
- `train.py`, `cv_worker.py` — grouped cross-validation.
- `test_submission.py` — end-to-end local submission check.
- `requirements.txt`, `check_environment.py` — dependencies and environment
  check.
- `VALIDATION_REPORT.md`, `ROOT_CAUSE_REPORT.md`, `EXPERIMENT_LOG.md` —
  measured results and diagnostics.

## Data and rule hygiene

- Use only the supplied `train.csv`; no scraping, external datasets, project
  owner lookups, or other participants' submissions/predictions.
- Do not commit `train.csv`, `test.csv`, `predictions.csv`, OOF files or other
  data artifacts. The repository ignores CSV files.
