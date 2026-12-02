# Experiment log — category specialist refinement

> **Leaderboard snapshot update (1 December 2026):** the user's latest screenshot
> shows a leading live score of **0.7208** and their score of **0.7398**. The
> older **0.7267** target below belongs to the earlier experiment snapshot and
> is retained as historical context.

## Current live score

User screenshot from Nov 30, Ship #4: **0.7398 live RMSLE**. Target: 0.7267.
The category-specific target-encoding-alpha build below has not yet been
submitted; it must not be associated with the 0.7398 live result.

## Retained change: category-specific target-encoding smoothing

The global model and specialist blend weights remain unchanged. The category
specialists now use these target-encoding alphas:

- `game`: alpha 1000
- `app`: alpha 300
- `tool`: alpha 1000

The global LightGBM encoder remains alpha 300. The alpha choices were screened
on a 678-row group holdout. They were then evaluated on a second 691-row
holdout created entirely from the first experiment's training partition. The
holdouts share zero project IDs; duplicate feature groups are not split.

| Evaluation | Alpha 300 for every specialist | Category-specific alphas |
|---|---:|---:|
| Holdout 1 (678 rows) | 0.655108 | **0.654675** |
| Disjoint holdout 2 (691 rows) | 0.626518 | **0.626341** |
| Pooled across both holdouts (1,369 rows) | 0.640837 | **0.640530** |
| Paired five-fold OOF on holdout-2 training data (3,131 rows) | 0.664707 | **0.664634** |

The improvement is small but has the same sign in all three checks. The OOF
comparison used identical folds and global predictions; only the three
specialist alphas changed.

## Rejected experiments

- Ridge meta-stacking: first holdout 0.65278 but worse on the disjoint second
  holdout. Not included.
- Category-language sub-specialists: a 2.5% blend worsened holdout RMSLE.
- Three-seed category specialists: did not improve the independent holdout.
- Per-category tree hyperparameters (game/tools 700 iterations, 31 leaves,
  25 minimum child samples; app 500/15/50): improved both individual holdouts
  in one screen but worsened the paired five-fold OOF comparison, so rejected.
- Re-cleaning features within each category: did not improve holdout.
- Huber/Tweedie, tail-weighted fitting, ExtraTrees and alternate expert
  boundaries: failed one or more independent validation checks.

## Integrity notes

- No external datasets, web scraping, owner lookups, hidden labels, or other
  participants' submissions/code were used.
- `hours_spent`, `log_hours`, `hours_bucket`, and `project_id` are never model
  features.
- The second validation holdout was rebuilt after detecting 111 overlapping
  IDs in an earlier random split. The earlier overlapping split was discarded.
- The updated predictor completed a 678-row run in 30.2 seconds; eight manual
  submission-contract checks passed. `py_compile` and dependency checks passed.
- The sandbox's `test_submission.py` subprocess wrapper stalled; the direct
  predictor was executed and audited separately. The final local package does
  not contain training/test CSVs or validation artifacts.
