# Hour Detective — model audit

## Main diagnosis

The submission pipeline was already structurally sound: it removed `project_id`
and target-derived columns from model inputs, preserved test-row order, wrote
the required two-column output, clipped predictions to the documented target
cap, and ran within the prediction time budget. The important limitation was
not an obvious file-format bug; it was the model's tendency to shrink
predictions toward the middle of the target range.

The supplied training data has 4,500 rows and a strongly right-skewed target.
That makes a single global regressor compromise between many small-hour
projects and a much smaller high-hour tail.

## Changes made

The existing CatBoost/LightGBM ensemble is retained as the base model. A
three-expert LightGBM model was added:

- a classifier estimates membership in `<10`, `10–<30`, and `>=30` hour groups;
- one regressor is trained on each group and predicts continuous log-hours;
- class probabilities weight the three expert predictions;
- the final output is a 50/50 blend of this mixture and the original base model.

The expert group labels are derived from training `hours_spent` only. They are
auxiliary training labels, not features. `hours_bucket` remains excluded from
all feature matrices. This avoids label leakage while giving the model a
specialized path for low-, medium-, and high-hour projects.

## Evidence

### Five-fold grouped OOF

| Model | Pooled OOF RMSLE |
|---|---:|
| Original CatBoost/LightGBM blend | 0.65430 |
| Three-expert mixture alone | 0.65727 |
| **Final 50/50 blend** | **0.65251** |

The final blend improved on four of five folds. The fold-level results and
exact validation details are in `VALIDATION_REPORT.md` and
`validation_results.json`.

### End-to-end holdout

On the same 678-row group-aware holdout:

| Predictor | RMSLE |
|---|---:|
| Previous full base ensemble | 0.66104 |
| New 50/50 mixture blend | **0.65787** |

The reduction was 0.00317 RMSLE. The final predictor passed all eight
`test_submission.py` checks and ran in 27.1 seconds in the build environment.

## Tests and safeguards

- `project_id`, `hours_spent`, `log_hours`, and `hours_bucket` are excluded from
  the feature matrix.
- The model uses only fields from the supplied training data.
- Exact duplicate feature rows are grouped in validation.
- The mixture is wrapped in error handling. If it fails or the runtime guard
  prevents fitting, the predictor keeps the original ensemble prediction.
- The prediction script uses a 540-second internal guard, below the
  competition's 10-minute maximum.

## Limitations and next step

The five-fold OOF evidence is one repeat (seed 42), not a completed 3 × 5
repeated-CV experiment. The fold workers completed separately and their saved
predictions were aggregated; the parent orchestration stalled in this build
environment. The end-to-end holdout is an additional diagnostic, not a
leaderboard score.

The reported public score of 0.7507 is materially higher than these local
validation results. This is a meaningful validation-distribution gap. Local
scores must not be presented as an expected public score, and the target
0.7267 cannot be guaranteed. The next evidence should come from a new Haggle
ship and its public evaluation, followed by hidden/final evaluation.

All experiments used only the supplied training data. No external data,
scraping, project-owner lookups, competitor code, or competitor predictions
were used.
