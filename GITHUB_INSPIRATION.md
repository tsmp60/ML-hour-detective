# GitHub research used for the Hour Detective experiment

This project uses the ideas below as research inspiration. No code, features,
model weights, datasets, predictions, or submissions were copied from other
participants.

## 1. Smoothed, fold-safe target encoding

Repository: https://github.com/vp916/heavy_equipment_price_prediction

The MIT-licensed project demonstrates smoothed target means for tabular
regression and emphasizes fitting encoders inside each training fold. Its
smoothing formula is:

`(category_count * category_target_mean + alpha * global_target_mean) / (category_count + alpha)`

For this project, the experiment uses `alpha=300` as a starting point, but
calculates each outer-training row's encoded values through inner
StratifiedGroupKFold out-of-fold encoding. Entire exact-duplicate groups are
kept together. Outer validation and test rows are encoded only from the
corresponding outer training labels.

CatBoost continues to receive the original categorical columns. Only
LightGBM receives the target-mean features. This avoids unnecessarily
replacing CatBoost's native categorical handling.

## 2. Frozen validation and a noise floor

Repository: https://github.com/theAfricanQuant/kaggle-research

This project documents frozen CV splits, OOF predictions, frequency encoding,
careful feature interactions, and the need for an experiment to beat the
validation noise floor. We applied the process ideas, not its code. The
repository's target-encoding notes motivated testing a strongly smoothed
variant; this project reimplements it with duplicate-group-aware inner folds.

## 3. Reproducible competition workflow

Repository: https://github.com/anyantudre/ml-competition-template

This MIT-licensed template is an example of separating experiments, OOF
validation, and submission checks. We used the workflow concept, not its code.

## What was tested here

On the supplied 4,500-row training table, a one-LightGBM-seed screen using the
same three 5-fold grouped split seeds compared the original features against
smoothed target means (`alpha=300`). The screen showed a small improvement in
fold mean and pooled OOF score, but the gain was close to paired fold noise.
It was a promising screening signal rather than proof for the full production
blend. The final package integrates the feature into LightGBM and updates
`cv_worker.py` so that `train.py` validates the same architecture used by
`predict.py`. The full three-seed LightGBM plus CatBoost validation must still
be run locally before claiming a new production CV score.

No online resources, external datasets, author lookups, hidden labels,
competitor submissions, or competitor code are used by the model.
