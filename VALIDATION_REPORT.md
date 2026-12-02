# ML — Hour Detective validation report

> **Leaderboard snapshot update (1 December 2026):** the user's latest screenshot
> shows a leading live score of **0.7208** and their score of **0.7398**. Any
> **0.7267** target references in the historical validation notes below refer
> to an earlier leaderboard snapshot.

## Latest retained category-specialist improvement

The global model is unchanged. The category layer now uses category-specific
smoothed target encoding for its own LightGBM specialists:

| Project category | Specialist blend weight | Specialist target-encoding alpha |
|---|---:|---:|
| `game` | 20% | 1000 |
| `app` | 10% | 300 |
| `tool` | 10% | 1000 |
| `website` | 0% | Not trained |
| `bot`, `other`, missing/unknown | 0% | Global fallback |

The global LightGBM target encoder continues to use alpha 300. These are
separate settings: the per-category alpha only affects the category-specific
specialist.

### Matched validation results

The alpha settings were selected on the first group-aware holdout and then
checked on a second, fully disjoint holdout. The second holdout was carved from
the first holdout's training partition, not from the full dataset, so the two
holdout ID sets have zero overlap. Exact duplicate feature groups were also
kept on one side of each split.

| Evaluation | Previous alpha 300 | Category-specific alpha | Change |
|---|---:|---:|---:|
| Holdout 1, 678 projects | 0.655108 | **0.654675** | -0.000433 |
| Holdout 2, 691 projects | 0.626518 | **0.626341** | -0.000177 |
| Both holdouts pooled, 1,369 projects | 0.640837 | **0.640530** | -0.000306 |
| Five-fold grouped OOF on holdout-2 training partition (3,131 rows) | 0.664707 | **0.664634** | -0.000073 |

The OOF comparison uses identical folds, training rows, feature processing,
and global model predictions. Only the specialist target-encoding alphas
change. The gain is small, but it is in the same direction in both disjoint
holdouts and the completed five-fold OOF comparison.

The final full-predictor smoke test on holdout 1 completed in 30.2 seconds and
scored **0.654675 RMSLE**. Eight manual contract checks passed: group isolation,
output columns, row count, ID order, unique IDs, finite/ranged predictions,
train/test schema, and no ID/target leakage. `python -m py_compile *.py` and
`python check_environment.py` also passed. The environment check found NumPy,
pandas, SciPy, scikit-learn, LightGBM, and CatBoost.

## Current model architecture

1. **Global CatBoost/LightGBM ensemble:** 25% CatBoost (1,177 iterations) and
   75% three-seed LightGBM (500 iterations per seed: 42, 2027, 2028).
2. **Three-expert LightGBM mixture:** 50% blend with the base ensemble. A
   classifier routes probabilities among `<10`, `10–<30`, and `>=30` hour
   ranges; three regressors predict continuous `log1p(hours_spent)`.
3. **KNN member:** 5% blend, 8 distance-weighted neighbors, 15 selected numeric
   features and 7 categorical features.
4. **Category specialists:** category-specific LightGBM experts for `game`,
   `app`, and `tool`, with blend weights 20%, 10%, and 10% respectively.
   `website` and smaller/unseen categories retain the global prediction.
5. **Target encoding:** 11 inner-fold, group-safe smoothed target-mean features.
   Global LightGBM alpha is 300; category specialist alphas are configurable
   independently as recorded above. CatBoost retains native categorical input.
6. **Feature cleanup:** constant columns, exact duplicate columns, and
   redundant `__log1p` copies are removed using only the current training rows.

All regressors predict in `log1p(hours_spent)` space. `project_id`,
`hours_spent`, `log_hours`, and `hours_bucket` are excluded from model inputs.
Predictions are clipped to the documented 140.7-hour cap.

## Experiments rejected in this round

- **Per-category tree-size changes:** looked better on the two small holdouts,
  but worsened the matched five-fold OOF comparison (0.664958 versus 0.664707).
  Rejected; the global specialist tree settings remain unchanged.
- **Three-seed category specialists:** failed to improve the independent holdout.
- **Category-language sub-specialists:** overfit and worsened holdout RMSLE.
- **Category-specific Ridge stacking:** improved the first holdout but worsened
  the fully disjoint second holdout. Rejected.
- **Extra per-category feature cleaning:** did not help.
- **Sample weighting, Huber/Fair, Tweedie, ExtraTrees, and alternative bucket
  boundaries:** gains did not survive independent validation; not included.

## Limitations and live leaderboard result

The latest screenshot supplied by the user shows a live Haggle RMSLE of
**0.7398** (Ship #4, Nov 30). The target is 0.7267, leaving 0.0131 RMSLE to
close. The alpha-specific version in this report has **not yet been shipped**;
0.7398 is the score from the previous submission, not this local candidate.

Local validation is diagnostic, not the hidden leaderboard score. The hidden
projects' labels are unavailable, so we cannot identify their exact residuals
or guarantee that a local improvement transfers by the same amount. The
category-alpha change has passed two disjoint holdouts and one paired five-fold
OOF comparison, but the only way to measure its public impact is a new Haggle
ship.

## Reproducibility

```bash
pip install -r requirements.txt
python check_environment.py
python test_submission.py
python train.py --repeats 1 --details
```

The direct full predictor on the diagnostic holdout passed manually. The
`test_submission.py` wrapper was not fully reproducible in this sandbox during
this round because its subprocess stalled; the direct predictor itself
completed, and all eight output/data-contract checks were run independently.
The full parent `train.py` orchestration also stalled in this sandbox on a
previous run; isolated CV workers are used for the completed five-fold report.
