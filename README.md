# ML — Hour Detective

A CPU-only Haggle submission for predicting `hours_spent` using only the
competition-provided `train.csv`. It does not access the internet or require
pretrained model files.

## Submission

Place Haggle's `train.csv` and `test.csv` beside these files, then run:

```bash
python predict.py
```

The script writes `predictions.csv` with exactly `project_id,hours_spent`, in
the same row order as `test.csv`. It uses at most two CPU threads, has
per-model error handling and a deterministic fallback, and stops starting new
models after 540 seconds to leave a 60-second margin below the 10-minute
competition limit.

## Current model

The predictor blends two complementary systems in `log1p(hours_spent)` space:

1. **Base ensemble (50% of final prediction):** 25% CatBoost and 75%
   three-seed LightGBM. CatBoost uses 1,177 iterations and the original
   engineered features. LightGBM uses 500 trees for each seed (42, 2027,
   2028), plus 11 fold-safe smoothed target-mean features.
2. **Three-expert mixture (50% of final prediction):** a LightGBM classifier
   estimates probabilities for projects in three training-target ranges:
   `<10`, `10–<30`, and `>=30` hours. Three specialist LightGBM regressors each
   predict continuous `log1p(hours_spent)` values. The probabilities combine
   their predictions, avoiding a hard class assignment.

The three expert labels are derived from `hours_spent` for training only.
Neither `hours_spent` nor the target-derived `hours_bucket` is a model input.
The `project_id` identifier is also excluded. All final predictions are
clipped to the documented 140.7-hour cap.

## Measured validation

The revised model completed a five-fold `StratifiedGroupKFold` validation with
exact duplicate feature rows kept in the same fold:

| Model | Pooled OOF RMSLE |
|---|---:|
| Original CatBoost + LightGBM blend | 0.65430 |
| Three-expert mixture alone | 0.65727 |
| **New 50/50 final blend** | **0.65251** |

The new blend improved on four of the five folds. On the separate 678-row
end-to-end holdout used by `test_submission.py`, RMSLE improved from 0.66104 to
0.65787. The revised predictor passed all eight submission checks and took
27.1 seconds in the build environment.

These are local validation measurements, not Haggle leaderboard scores. The
public leaderboard result can differ because the hidden/public test projects
may have a different distribution. In particular, these results do not
establish that the public score will reach 0.7267.

See `VALIDATION_REPORT.md` for fold-level scores, methodology, and limitations.

## Local commands

```bash
python test_submission.py
python train.py --repeats 1 --details
```

`test_submission.py` exercises the full predictor with a group-aware local
holdout and checks the output file, row order, value range, schema, leakage,
and stale-output handling. `train.py` runs development-time grouped CV; it is
not part of Haggle's prediction command.

## Important files

- `predict.py` — Haggle entry point.
- `models.py`, `config.py`, `model_config.json` — model factories and settings.
- `features.py`, `data_utils.py`, `target_encoding.py` — feature handling,
  input validation, and leakage-safe target encoding.
- `train.py`, `cv_worker.py` — grouped cross-validation.
- `test_submission.py` — end-to-end local submission check.
- `VALIDATION_REPORT.md`, `AUDIT_REPORT.md` — measured results and audit notes.

## Data and rule hygiene

- Use only the supplied `train.csv`; no scraping, external datasets, project
  owner lookups, or other participants' submissions/predictions.
- Do not commit `train.csv`, `test.csv`, `predictions.csv`, OOF files, or other
  CSV data artifacts. The repository ignores CSV files.
- Do not add identifier or target-derived columns to model inputs.
