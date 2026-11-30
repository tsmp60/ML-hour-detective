# Hour Detective validation report

## Previously completed production baseline

User-reported local run: 3 repeats × 5 StratifiedGroupKFold folds, exact duplicate
feature rows grouped together.

| Model | Pooled OOF RMSLE | Fold mean ± sample SD |
|---|---:|---:|
| CatBoost | 0.66287 | 0.66571 ± 0.02192 |
| Three-seed LightGBM | 0.65442 | 0.65855 ± 0.01815 |
| 75/25 blend | **0.65398** | **0.65713 ± 0.01912** |

The blend won 11/15 paired folds against LightGBM alone. The user's local
baseline `python test_submission.py` passed all listed checks, measured 27.3
seconds, and produced a diagnostic holdout RMSLE of 0.6686.

## Target-encoding screen

An isolated one-seed LightGBM experiment on the same 3 × 5 grouped folds gave:

| Measure | Baseline | Alpha-300 target means |
|---|---:|---:|
| Mean fold RMSLE | 0.658669 | **0.658343** |
| Fold SD | 0.019305 | **0.017979** |
| Pooled OOF RMSLE | 0.653664 | **0.653259** |
| Paired wins | — | 10/15 |

Paired mean fold improvement was 0.000326 with paired-difference SD 0.002277.
The improvement is small, and one of the three repeat-level results worsened.
This was a one-seed screen, not a full evaluation of the final production
blend.

## Current package status

The submitted `predict.py` now uses the same target-encoding method for
LightGBM, and `cv_worker.py` has been updated so `python train.py --details`
validates that same design. **No full three-seed-plus-CatBoost result for this
updated architecture is claimed yet.** Run the commands below locally and use
the new output as the final validation record:

```bash
python train.py --details
python test_submission.py
```

The first command is development-time repeated CV and is not subject to
Haggle's 10-minute prediction limit. The second command tests the exact Haggle
entry point locally. The updated predictor passed the local submission harness in this build
environment: all checks passed, runtime 17.3 seconds, diagnostic holdout RMSLE
0.6610. Recheck on the submission computer because hardware and library versions
may differ. The holdout RMSLE is not a Haggle leaderboard score.

Do not treat local CV as a leaderboard result. Do not select settings using the
noisy live score.
