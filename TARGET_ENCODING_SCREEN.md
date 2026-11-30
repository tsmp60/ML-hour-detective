# Target-encoding screening results

## Why this was tested

Two public tabular-regression repositories motivated trying smoothed target
means while keeping validation frozen. This is an experiment, not copied code:
see `GITHUB_INSPIRATION.md` for links and method notes.

## Screen design

- Data: the supplied 4,500-row `train.csv`; IDs and labels were cross-checked
  against the uploaded baseline OOF file.
- Model: one LightGBM seed (42), 500 trees, existing LightGBM hyperparameters.
- Validation: 3 repeats × 5 `StratifiedGroupKFold` folds.
- Groups: exact duplicate engineered feature rows stay together.
- Same split seeds and model seed for baseline and candidate.
- Candidate: 11 smoothed target-mean features (7 single categorical keys and
  4 selected categorical pairs), `alpha=300`; training values are generated
  with inner group-aware OOF encoding. Frequency features are off.
- The baseline and candidate are compared on identical fold indices.

## Results

| Measure | Baseline features | Alpha-300 target means |
|---|---:|---:|
| Mean fold RMSLE | 0.658669 | **0.658343** |
| Sample SD across 15 fold scores | 0.019305 | **0.017979** |
| RMSLE after averaging the 3 log-space OOF predictions per row | 0.653664 | **0.653259** |
| Folds won by candidate | — | 10/15 |

Paired fold difference (candidate minus baseline): `-0.000326` mean, `0.002277`
sample SD. The candidate's repeat-level pooled scores were:

| Repeat | Baseline | Candidate |
|---:|---:|---:|
| 1 | 0.658229 | 0.656940 |
| 2 | 0.661309 | 0.660893 |
| 3 | 0.657263 | 0.657885 |

The candidate improved two repeats and worsened one. The mean gain is much
smaller than the paired fold variation. This is a promising hint, **not proof
of a production improvement**.

## Deployment decision

The final submission package integrates the alpha-300 target means into
LightGBM only, while preserving the existing 75% LightGBM / 25% CatBoost blend.
This is a conservative, reversible experiment: set `use_target_encoding` to
`false` in `model_config.json` to restore the previous LightGBM feature matrix.

`cv_worker.py` and `train.py` have been updated to evaluate the same
three-LightGBM-seed plus CatBoost architecture as `predict.py`. The completed
screen above used one LightGBM seed, so it does not establish a new full
production CV score. Run `python train.py --details` locally and record its
result before making claims about the final blend. Do not tune against the live
leaderboard.
