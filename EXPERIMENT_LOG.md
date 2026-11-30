# Experiment log — Hour Detective

## Retained: category specialists (November 30, 2026)

Tested separate LightGBM regressors for `game`, `app`, `website`, and `tool`.
Each model trains only on rows from its category, uses 500 iterations and
seed 42, and contributes a 15% correction only to matching predictions. All
other categories retain the global model.

| Validation | Global | With specialists | Delta |
|---|---:|---:|---:|
| Grouped OOF, seed 42 | 0.651534 | 0.651243 | -0.000291 |
| Grouped OOF, seed 2027 | 0.654818 | 0.654173 | -0.000645 |
| Same 678-row holdout | 0.6565 | 0.6555 | -0.0010 |

The seed-42 integrated OOF used five individually completed `cv_worker.py`
processes because the parent orchestrator timed out in the build environment.
All five worker outputs covered 4,500 rows exactly once. On seed 42, category
specialists produced predictions for 4,284 rows; the 216 rows from smaller
categories remained on the global model. The holdout was tested with the same
split and same code, first disabling and then enabling the specialist option.

## Rejected: two-sided sample weighting

Extra weights for `<2` hour, `20–50`, `50–100`, and `>=100` hour projects
appeared helpful in two CV seeds but clearly worsened the independent holdout.
Do not enable this experiment in production.

## Earlier retained components

- Training-only feature schema cleanup: removed constant columns, exact
  duplicate columns and redundant `__log1p` copies. It improved two grouped
  CV seeds and the independent holdout.
- Three-expert LightGBM mixture: retains the original `<10`, `10–<30`, `>=30`
  hour boundaries after alternative boundaries failed holdout validation.
- KNN member: 5% blend; small complementary gain on OOF and holdout.
- Leakage-safe smoothed target encoding: alpha 300; smaller alpha did not
  generalize to the second seed and holdout.

## Rejected alternatives

Huber/Fair, Tweedie, CatBoost depth/combination variants, ExtraTrees, expanded
target encodings, linear/isotonic/spline calibration, domain-ratio weighting,
and aggressive blend-weight optimization were not retained because gains did
not survive independent grouped validation.

## Interpretation

Category specialists add a small, repeatable gain on the observed project
families, but the leave-one-category/language-out stress test shows that
unseen cohorts remain difficult. This is a generalization limitation, not a
reason to add a specialist for every tiny category: very small cohorts do not
have enough rows to fit a reliable independent model.
