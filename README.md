# ML — Hack Club Haggle Hour Detective

A CPU-friendly submission for Haggle's Hour Detective competition. It trains
from the supplied `train.csv`, predicts `hours_spent` for `test.csv`, and writes
`predictions.csv` in the required row order.

## Install and run

```bash
pip install -r requirements.txt
python check_environment.py
python test_submission.py
```

Haggle runs `python predict.py` with `train.csv` and `test.csv` beside the
script. The predictor uses no network access and does not require any external
data or model downloads. `train.py` is a local development/validation utility;
it is not required by Haggle during prediction.

## Model architecture

1. **Global ensemble:** 25% CatBoost and 75% three-seed LightGBM, trained on
   `log1p(hours_spent)`.
2. **Three-hour-range mixture:** a LightGBM classifier routes probabilistically
   among `<10`, `10–<30`, and `>=30` hour experts. Its output is blended 50%
   with the global ensemble.
3. **KNN component:** an 8-neighbor, distance-weighted member with a 5% blend.
4. **Category specialists:** category-only LightGBM regressors for `game`,
   `app`, and `tool`. The global model remains the fallback. Specialist blend
   weights are 20%, 10%, and 10%, respectively; `website`, `bot`, `other`, and
   unknown categories keep the global prediction.
5. **Category-specific target encoding:** within the specialist only,
   `game` uses alpha 1000, `app` alpha 300, and `tool` alpha 1000. The global
   LightGBM encoder continues to use alpha 300.
6. **Feature cleanup:** constant, exact-duplicate, and redundant log-copy
   features are removed using only training rows. CatBoost retains native
   categorical feature handling.

The category-specific alphas are configurable in `model_config.json` under
`category_expert_target_encoding_alphas`. Blend weights are configured in
`category_expert_blend_weights`. Global model settings are also in that JSON.

## Submission integrity checks

`python test_submission.py` checks both the output contract and whether every
configured ensemble component actually ran. This matters because the predictor
has graceful fallbacks: a broken optional model can otherwise still leave a
valid-looking `predictions.csv`. The check now verifies CatBoost, every
configured LightGBM seed, target encoding, the hour-range mixture, KNN, and
eligible category specialists.

## Validation status

The current candidate improved two disjoint group-aware holdouts and a paired
five-fold OOF comparison by small amounts. It scored 0.654675 RMSLE on the
678-row diagnostic holdout in 30.2 seconds, and eight manual output/data
contract checks passed. The sandbox's `test_submission.py` subprocess wrapper
stalled during this round, so the full wrapper was not marked passed; the direct
predictor was run and its outputs audited independently.

The user's latest screenshot reports **0.7398 live RMSLE** (Ship #4); that
result belongs to the previous submission. This new category-alpha candidate
has not yet been shipped. Local validation is not a guarantee of hidden-test
performance.

See `VALIDATION_REPORT.md`, `EXPERIMENT_LOG.md`, and `ROOT_CAUSE_REPORT.md` for
experiments, rejected ideas, and validation details.
