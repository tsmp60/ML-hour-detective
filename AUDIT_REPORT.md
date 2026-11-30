# Final code and submission audit

- Category-specialist models are configured for `game`, `app`, `website`, and
  `tool` only; other categories use the global fallback.
- The specialist blend weight is 0.15 and is configurable in `model_config.json`.
- Both `predict.py` and `cv_worker.py` use the same category list, 500 iteration
  count, seed 42, 100-row minimum and target-encoding rules.
- `python -m py_compile *.py`: passed.
- `python check_environment.py`: NumPy, pandas, SciPy, scikit-learn, LightGBM
  and CatBoost all imported successfully.
- `python test_submission.py` with specialists enabled: 8/8 checks passed;
  runtime 24.9 seconds; local holdout RMSLE 0.6555.
- The identical holdout with `use_category_experts=false`: 8/8 checks passed;
  runtime 27.3 seconds; local RMSLE 0.6565.
- All five seed-42 `cv_worker.py` folds completed individually. They produced
  pooled OOF RMSLE 0.651243 with specialists versus 0.651534 without them.
- The parent `train.py --repeats 1 --details` process exceeded the build
  environment execution window after fold 1 while launching fold 2. This is
  documented; do not claim that parent command completed here.
- Package must exclude `train.csv`, `test.csv`, `predictions.csv`, OOF arrays,
  `.git`, and `__pycache__`.

The user-reported public leaderboard RMSLE is 0.7464. Local results do not
predict the hidden score exactly and no claim is made that 0.7267 has been
reached.
