# Hour Detective final model audit

## Deployed architecture

The submission combines the previous validated 75/25 CatBoost-LightGBM blend
with a small, fold-safe target-encoding feature set on LightGBM only.

- CatBoost: 1,177 iterations, depth 6, original engineered features.
- LightGBM: 3 seeds, 500 trees per seed, original features + 11 smoothed
  target-mean features.
- Blend: 75% LightGBM + 25% CatBoost in log-target space.
- Target encoder: alpha 300, inner 5-fold StratifiedGroupKFold; duplicate
  engineered feature groups remain together.
- Test rows are encoded using statistics from the entire supplied training set.

## Why CatBoost remains

The latest user-reported baseline run measured pooled OOF RMSLE 0.65398 for the
75/25 blend versus 0.65442 for LightGBM alone. The blend beat LightGBM in 11/15
folds. The difference is small, but deleting CatBoost was not supported by the
paired result.

## Target-encoding evidence

The separate target-encoding screen used one LightGBM seed and identical 3 × 5
grouped folds:

| Measure | Baseline | Alpha-300 target encoding |
|---|---:|---:|
| Mean fold RMSLE | 0.658669 | 0.658343 |
| Fold SD | 0.019305 | 0.017979 |
| Pooled OOF RMSLE | 0.653664 | 0.653259 |
| Folds won | — | 10/15 |

This gain is small (0.000326 in mean fold RMSLE) and smaller than paired fold
variation (paired delta SD 0.002277). The three repeat-level results were
0.658229 → 0.656940, 0.661309 → 0.660893 and 0.657263 → 0.657885. Thus, two
repeats improved and one worsened.

**Important limitation:** this screening run used one LightGBM seed and is not
a completed validation of the final three-seed LightGBM plus CatBoost blend.
The package therefore does not claim a new full-production OOF score. `train.py`
and `cv_worker.py` have been updated to validate the exact deployed architecture
on 3 × 5 grouped folds. The new result should be recorded after that local run.

## Runtime and submission safety

- Haggle runs `python predict.py` with CPU only, no internet, and a 10-minute
  maximum per evaluation run.
- Local research (`python train.py`) is not the competition prediction command
  and may take longer than 10 minutes.
- `predict.py` limits numerical libraries to two threads and stops starting new
  ensemble members at 540 seconds, leaving a 60-second buffer.
- CatBoost and every LightGBM seed are independently guarded. If target encoding
  fails, LightGBM falls back to the original features. If one model family
  fails, the other can still predict; if all models fail, a deterministic
  training-median fallback writes valid predictions.
- The updated target-encoded predictor passed the local ship-check harness in
  this build environment: 17.3 seconds and diagnostic holdout RMSLE 0.6610.
  Re-run `python test_submission.py` on the submission computer because runtime
  and package versions may differ. The holdout metric is not a Haggle score.

## Data integrity

Only the supplied `train.csv` is used. The project does not use external data,
scraping, participant submissions or participant predictions. CSV artifacts
are excluded from Git. Label-derived columns and identifiers are excluded from
model features.
