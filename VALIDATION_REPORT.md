# ML — Hour Detective validation report

## Measured results

| Model | Pooled OOF RMSLE |
|---|---:|
| CatBoost alone | 0.66378 |
| Three-seed LightGBM + target encoding | 0.65556 |
| Three-expert mixture alone | 0.65727 |
| Original 25% CatBoost / 75% LightGBM blend | 0.65430 |
| **Final 50% base / 50% expert-mixture blend** | **0.65251** |

The new blend improves pooled OOF RMSLE by **0.00178** over the original base ensemble.

- Final blend fold mean ± sample SD: **0.65226 ± 0.02018**
- Original blend fold mean ± sample SD: 0.65406 ± 0.01961
- The final blend improved on **4 of 5** folds.
- Validation uses one `StratifiedGroupKFold` split seed (42), with exact duplicate engineered-feature rows kept together.

### Fold-level scores

| Fold | CatBoost | Three-seed LightGBM | Expert mixture | Original blend | Final blend |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.64872 | 0.63147 | 0.62853 | 0.63226 | 0.62697 |
| 2 | 0.68545 | 0.68717 | 0.68416 | 0.68361 | 0.68084 |
| 3 | 0.65318 | 0.64641 | 0.65489 | 0.64432 | 0.64619 |
| 4 | 0.66215 | 0.64794 | 0.64932 | 0.64823 | 0.64553 |
| 5 | 0.66878 | 0.66345 | 0.66815 | 0.66188 | 0.66180 |

## Separate end-to-end holdout

The exact `test_submission.py` group-aware 15% split contains 678 held-out projects. Running the full production predictor on that split gave:

| Predictor | RMSLE |
|---|---:|
| Original CatBoost + three-seed LightGBM | 0.66104 |
| New 50/50 blend with three-expert mixture | **0.65787** |

The improvement is **0.00317**. The new predictor completed in **27.1 seconds** in this environment and passed all eight checks in `test_submission.py`.

## Architecture

1. **Base ensemble:** 25% CatBoost (1,177 iterations) and 75% three-seed LightGBM (500 iterations each). LightGBM uses 11 fold-safe smoothed target means; CatBoost uses the original engineered features.
2. **Three-expert model:** a LightGBM classifier estimates the probabilities of three hour ranges: `<10`, `10–<30`, and `>=30`. One continuous LightGBM regressor is fitted for each range.
3. **Final blend:** 50% base ensemble and 50% probability-weighted expert prediction, all in `log1p(hours_spent)` space.

The expert classes are auxiliary training labels derived from `hours_spent`. Neither `hours_bucket` nor `hours_spent` is used as a feature. Project ID is also excluded from model inputs.

## Important limitations

- This is one complete five-fold grouped OOF run, not the previous planned 3 × 5 repeated-CV run. The parent `train.py` orchestration stalled in this execution environment; every fold worker completed when run separately, and all five saved folds were aggregated here.
- The 15% holdout and OOF results are local validation diagnostics. They are not Haggle leaderboard scores.
- Your reported public leaderboard RMSLE of 0.7507 is materially higher than these local results. That gap means the local validation split may not match the hidden/public test distribution. We cannot infer a 0.7267 public score from local CV.
- The 50/50 mixture weight was selected from the five-fold OOF blend screen and confirmed on one group-aware holdout. It should be treated as a promising candidate, not an established optimum.

All experiments used only Haggle's supplied training data. No external datasets, scraping, project-owner lookups, or competitor submissions were used.
