# ML — Hour Detective validation report

## Latest retained change: category-specific LightGBM specialists

The production predictor now adds a small category-specialist correction after
its global ensemble. It trains one LightGBM regressor for each of four
well-represented `project_category` values: `game`, `app`, `website`, and
`tool`. Each specialist sees only training rows from its own category and
predicts only validation/test rows with the matching category. The global
ensemble remains the fallback for `bot`, `other`, missing, and unrecognized
categories. The specialist contributes 15% of the prediction only on rows for
which the corresponding model successfully fits.

The special models use 500 LightGBM iterations, seed 42, the same cleaned
feature schema and the same fold-safe target encodings as the global LightGBM
pipeline. They do not use project IDs or target-derived columns as model
inputs. The output remains continuous `log1p(hours_spent)` and is clipped to
the documented 140.7-hour cap after blending.

### Validation results

| Test | Without category specialists | With 15% specialists | Change |
|---|---:|---:|---:|
| Integrated 5-fold grouped OOF, seed 42 | 0.651534 | **0.651243** | -0.000291 |
| Separate 5-fold grouped OOF, seed 2027 | 0.654818 | **0.654173** | -0.000645 |
| Same 678-row group holdout via `test_submission.py` | 0.6565 | **0.6555** | -0.0010 |

The seed-42 integrated OOF result was pooled manually from all five isolated
`cv_worker.py` outputs. Each worker completed and produced the required arrays;
the parent `train.py` orchestration timed out in this build environment while
launching fold 2. The same five folds were run individually and every row was
covered exactly once. The separate seed-2027 comparison was run by an isolated
category-specialist experiment using the same data and specialist design.
The holdout comparison used the exact same group-aware 3,822/678 split, first
with specialists disabled and then enabled.

On the integrated seed-42 OOF predictions, specialists covered 4,284 of 4,500
rows. The remaining 216 rows were in categories left on the global fallback.
The pooled improvement is small and does not occur in every category: the
`website` subset was slightly worse, while `game`, `app`, and `tool` improved.
That is why the specialists are kept at a conservative 15% blend rather than
replacing the global model.

### Final predictor verification

`python test_submission.py` was run with category specialists enabled. It
passed all 8 checks and reported a 0.6555 local group-holdout RMSLE in 24.9
seconds. The comparison with specialists disabled passed all 8 checks too,
scoring 0.6565 in 27.3 seconds.

The 8 checks cover:

- Group-aware holdout construction.
- Haggle-style predictor execution.
- Exact output column names and row count.
- Project IDs and original test-row order.
- Finite predictions within 0–140.7 hours.
- Train/test edge-case schema handling.
- No ID or label-derived feature leakage.
- Stale-output protection.

`python -m py_compile *.py` passed. `python check_environment.py` found all six
runtime dependencies installed: NumPy, pandas, SciPy, scikit-learn, LightGBM,
and CatBoost.

## Current model design

1. **Global base model:** 25% CatBoost (1,177 iterations) and 75% three-seed
   LightGBM (500 iterations per seed: 42, 2027, 2028).
2. **Three-expert mixture:** blended 50/50 with the global base model. A
   classifier estimates `<10`, `10–<30`, and `>=30` hour ranges; three
   regressors predict continuous log-hours within those ranges.
3. **KNN member:** 5% blend, 8 distance-weighted neighbors, 15 selected numeric
   features and 7 categorical features.
4. **Category specialists:** 15% blend on `game`, `app`, `website`, and `tool`
   rows only. All other categories use the global ensemble.
5. **Target encoding:** LightGBM receives 11 inner-fold, group-safe smoothed
   target-mean features with alpha 300. CatBoost keeps native categorical
   inputs.
6. **Feature cleanup:** constant columns, exact duplicate columns and
   redundant `__log1p` copies are removed using the training partition only.

Every model predicts in `log1p(hours_spent)` space, matching RMSLE for
non-negative predictions. `project_id`, `hours_spent`, `log_hours`, and
`hours_bucket` are excluded from model features. No external data, scraping,
project-owner lookups, competing submissions or hidden labels are used.

## Earlier feature-cleanup comparison

| Validation | Original features | Cleaned features | Difference |
|---|---:|---:|---:|
| 5-fold grouped CV, seed 42 | 0.651974 | **0.651534** | -0.000440 |
| 5-fold grouped CV, seed 2027 | 0.655114 | **0.654818** | -0.000296 |
| Separate 678-row group holdout | 0.657815 | **0.656761** | -0.001054 |

The final integrated holdout test above uses the same validation harness and
now reports 0.6555 with category specialists enabled.

## Rejected experiments

- **Two-sided target sample weighting:** appeared to improve two CV seeds but
  worsened the independent holdout; rejected.
- **Huber/Fair regression:** tiny improvements did not survive the second
  grouped split; rejected.
- **Tweedie regression:** improved one OOF experiment but worsened the separate
  holdout; rejected.
- **CatBoost categorical-combination/depth variants:** worse holdout; rejected.
- **ExtraTrees:** no useful blend gain; rejected.
- **Expanded target encodings:** increased standalone LightGBM OOF error;
  rejected.
- **Alternative expert thresholds:** `<5 / 5–<20 / >=20` helped one CV seed
  but worsened the independent holdout; original thresholds retained.
- **Target-encoding alpha 200:** worse on another seed and holdout; default 300
  retained.
- **Post-hoc calibration and global blend-weight optimization:** did not
  generalize to independent validation; rejected.
- **Nearest-neighbor weights above 5%:** not retained; small fixed 5% blend is
  the only tested useful KNN contribution.

## Limitations

The user reports a public Haggle leaderboard RMSLE of 0.7464 and a target of
0.7267. Local grouped validation and a 678-row holdout are diagnostics, not the
hidden leaderboard test. The latest category specialist has produced a
repeatable but modest local improvement; it has not been submitted and cannot
be claimed to have changed the public score.

The full `train.py --repeats 1 --details` orchestration exceeded this build
environment's execution window while starting fold 2. All five seed-42
`cv_worker.py` processes were then run separately, completed, and pooled to
calculate the integrated five-fold OOF result. Run the training command on a
normal local machine to generate its JSON/report artifacts in one invocation.

## Dependencies

`requirements.txt` lists the six direct runtime dependencies. The local
`check_environment.py` verifies importability. A normal internet-connected
machine can install them with:

```bash
pip install -r requirements.txt
```

The build sandbox did not have outbound access to package indexes, so a fresh
network download was not independently tested here. The installed runtime
versions passed the dependency check.
