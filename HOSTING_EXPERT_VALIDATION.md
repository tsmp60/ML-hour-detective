# Hosting-expert validation and audit notes

## Change

Added six LightGBM specialists, each trained only on one represented value of
`hosting_type`:

- `custom`
- `github-pages`
- `github-repo`
- `itch`
- `vercel`
- `hack-club`

Each expert uses 450 boosting iterations, 15 leaves, 25 minimum child rows,
learning rate 0.025, and fold-safe target encoding with alpha 500. A row is
blended as `0.85 * previous_prediction + 0.15 * host_expert_prediction` only
when its host is one of these categories and the expert has at least 150
training rows. Other projects retain the previous prediction.

The specialist layer is applied after the project-category layer in both
`predict.py` and the CV worker. No target-derived test columns, outside data,
web lookups, or owner information are used.

## Five-fold grouped OOF results

All rows were predicted out of fold using the same five `StratifiedGroupKFold`
splits and exact-duplicate groups as the baseline. The base CatBoost, LightGBM,
bucket, KNN, and category-specialist predictions are unchanged.

| Fold | Previous ensemble | With host experts | Difference |
|---:|---:|---:|---:|
| 1 | 0.628680 | 0.628656 | −0.000024 |
| 2 | 0.678497 | 0.676247 | −0.002249 |
| 3 | 0.643371 | 0.641479 | −0.001891 |
| 4 | 0.643576 | 0.641812 | −0.001764 |
| 5 | 0.660437 | 0.661678 | +0.001241 |
| **Pooled** | **0.651136** | **0.650193** | **−0.000943** |

Four of five folds improved; the fifth regressed. The pooled result improved.

## Paired Haggle-style predictor check

`test_submission.py` created the same grouped 85%/15% training/test partition for
both versions and executed the real `predict.py` entry point:

| Version | Rows held out | RMSLE | Predictor runtime |
|---|---:|---:|---:|
| Original ensemble, host experts disabled | 678 | 0.654675 | 22.31 s |
| Updated ensemble, host experts enabled | 678 | **0.652998** | 24.71 s |

Both runs passed the output contract. The updated run also confirmed that the
hosting-specialist stage executed. Runtime is well below Haggle's 10-minute
prediction limit in this environment; hardware can change runtime.

## Additional split checks

A separate grouped split with random seed 2028 (3,600 train / 900 validation)
scored 0.666671 before the host blend and 0.664845 with it. An earlier seed-2027
split scored 0.637536 before and 0.636599 after. These splits are useful
consistency checks, but they are not external datasets; all rows belong to the
same supplied 4,500-row training file.

## Rejected experiments

- **Recovered LOC:** `avg_file_length * num_source_files` looked promising in a
  smaller LightGBM-only check, but with the full ensemble on the same 901-row
  holdout it changed RMSLE from 0.637536 to 0.638459. Not included.
- **Churn-count reconstruction:** constrained reconstruction from rounded line
  counts and `churn_ratio` worsened five-fold OOF RMSLE from 0.651136 to
  0.652837. Not included.
- **Language/framework specialists:** small development-fold gains did not
  transfer to the separate exploratory split. Not included.
- **Four-range experts:** did not beat the current three-range mixture.
- **Global calibration offsets / subtracting 1.17:** cross-fitted calibration
  did not justify a fixed global adjustment. Not included.
- **Separate 100+ hour outlier expert:** worsened the overall holdout. Not
  included.

## Interpretation and limitations

The hosting experts give a small but repeatable local improvement and add only
about 2.4 seconds to the paired predictor runtime. This is not enough evidence
to claim that a public Haggle score will reach 0.7208. The hidden evaluation
sample may have a different composition, and leaderboard results cannot be
reproduced without its labels. Do not ship solely on the basis of this report;
run `python test_submission.py` on the exact source tree first.
