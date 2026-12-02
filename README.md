# ML — Hack Club Haggle Hour Detective

A CPU-only submission for Haggle's Hour Detective competition. It trains from
Haggle's supplied `train.csv`, predicts `hours_spent` for `test.csv`, and writes
`predictions.csv` in the original test-row order.

## Install and run

```bash
pip install -r requirements.txt
python check_environment.py
python test_submission.py
```

Haggle runs `python predict.py` with `train.csv` and `test.csv` beside the
script. Prediction uses no network access, external datasets, pretrained model
files, or project-owner lookups. `train.py` and `cv_worker.py` are local
validation tools, not required by Haggle during prediction.

## Model architecture

1. **Global ensemble:** 25% CatBoost and 75% three-seed LightGBM, trained on
   `log1p(hours_spent)`.
2. **Three-range mixture:** a LightGBM classifier routes probabilistically
   among `<10`, `10–<30`, and `>=30` hour experts. This mixture contributes 50%
   to the CatBoost/LightGBM blend.
3. **KNN member:** an 8-neighbor, distance-weighted model blended at 5%.
4. **Project-category specialists:** category-only LightGBM models for
   `game`, `app`, and `tool`, blended at 20%, 10%, and 10%, respectively.
5. **Hosting-type specialists (new):** six LightGBM models trained separately
   for `custom`, `github-pages`, `github-repo`, `itch`, `vercel`, and
   `hack-club`. Each contributes 15% only to projects in its own hosting family.
   Each expert requires at least 150 training rows; rare and unseen hosting
   types retain the previous ensemble prediction.
6. **Fold-safe target encoding:** LightGBM and specialists use inner-fold,
   duplicate-group-safe smoothed target means. Hosting experts use alpha 500.
7. **Feature cleanup:** constant, exact-duplicate, and redundant log-copy
   features are removed consistently. CatBoost retains native categorical
   feature handling.

Global and specialist settings are configurable in `model_config.json`.

## Why the hosting layer was kept

It was the only new specialist family from this audit that improved the full
ensemble on the grouped OOF run and on paired predictor holdouts. Several other
ideas were tested and rejected: reconstructed LOC worsened the complete model
on a paired holdout; recovered churn counts worsened five-fold OOF; language and
framework experts did not transfer to another split; four-range experts and
blind global calibration also failed to improve validation. Those rejected
features and corrections are not in this package.

## Validation snapshot

| Evaluation | Original ensemble | With hosting experts | Change |
|---|---:|---:|---:|
| Five-fold grouped OOF, 4,500 rows | 0.651136 | **0.650193** | −0.000943 |
| Paired GroupShuffleSplit, 678 rows | 0.654675 | **0.652998** | −0.001677 |
| Additional grouped split, seed 2028, 900 rows | 0.666671 | **0.664845** | −0.001826 |

On the paired 678-row predictor test, runtime increased from 22.31 seconds to
26.38 seconds. The full submission path passed `test_submission.py`, including
CSV schema, ID order, range, stale-output, and specialist-execution checks.

These are local validation results, not a Haggle leaderboard score. The live
score is evaluated on unseen projects and can vary with the hidden sample. This
candidate has not yet been shipped, and it does not guarantee a 0.7208 score.

See `HOSTING_EXPERT_VALIDATION.md` for fold-level results and limitations.
