# ML — Hour Detective

A CPU-only Haggle submission for predicting `hours_spent` from the supplied
`train.csv`. It uses only the competition data and does not access the internet.

## Submission

Put Haggle's `train.csv` and `test.csv` beside these files, then Haggle runs:

```bash
python predict.py
```

The script writes `predictions.csv` with exactly `project_id,hours_spent`, in
the same row order as `test.csv`. It trains at prediction time, uses at most two
CPU threads, has per-model error handling, a deterministic fallback and a
540-second internal safety guard (60 seconds below the 10-minute competition
limit).

## Deployed model

- **CatBoost:** 1,177 iterations, depth 6; original 188-feature matrix.
- **LightGBM:** three seeds (42, 2027, 2028), 500 trees each; original engineered
  features plus 11 smoothed target-mean features.
- **Blend:** 75% LightGBM + 25% CatBoost, in `log1p(hours_spent)` space.
- **Target encoding:** alpha 300; 5-fold `StratifiedGroupKFold` inner OOF
  encodings for training rows. Exact duplicate feature groups are kept together.
  Test encodings are mapped from the complete training partition. This encoder
  is applied to LightGBM only; CatBoost retains its native categorical inputs.
- Predictions are clipped to the official 140.7-hour cap.

The target-encoding features were inspired by public tabular-regression
research, but the implementation is original and uses only the supplied
competition data. See `GITHUB_INSPIRATION.md` and `TARGET_ENCODING_SCREEN.md`.

## Evidence and limitations

Your last completed baseline run (before target encoding) reported pooled OOF
RMSLE 0.65398 and fold mean ± sample SD 0.65713 ± 0.01912 over 3 × 5 grouped
folds. On a separate, one-LightGBM-seed screen, alpha-300 target encoding
changed the paired results from 0.658669 ± 0.019305 to 0.658343 ± 0.017979;
pooled OOF RMSLE changed from 0.653664 to 0.653259, winning 10/15 folds.

That is a small, promising screening gain—not proof that the full three-seed
LightGBM/CatBoost production blend will improve by the same amount. The final
submission includes the technique as a conservative experiment, while
`train.py` now validates the exact deployed design on 3 × 5 duplicate-grouped
folds. Run that validation locally before shipping if you have time. Do not
claim a final production CV score until that run completes.

The updated target-encoded predictor passed the local submission harness in
this build environment: all checks passed, runtime was 17.3 seconds, and the
diagnostic group-aware holdout RMSLE was 0.6610. This holdout is not the Haggle
score, and runtime can differ on Haggle hardware. Re-run `python test_submission.py`
on your machine before shipping.

## Local validation commands

```bash
python train.py --details
python test_submission.py
```

`train.py` is development-time cross-validation and can take more than 10
minutes. It is not run by Haggle. Haggle's 10-minute limit applies to each
`python predict.py` evaluation run.

## Important files

- `predict.py` — Haggle entry point.
- `train.py`, `cv_worker.py` — repeated, duplicate-grouped validation using the
  same target-encoding approach as the submitted predictor.
- `target_encoding.py` — fold-safe smoothed target encoder.
- `features.py` — leakage-safe feature engineering and train/test schemas.
- `models.py` — deterministic LightGBM/CatBoost factories.
- `config.py`, `model_config.json` — shared labels, runtime and model settings.
- `test_submission.py` — end-to-end local test of `predict.py`.
- `AUDIT_REPORT.md`, `VALIDATION_REPORT.md` — design and measured evidence.

## Rules and hygiene

- Use only the supplied `train.csv`; no scraping, external datasets or lookups.
- Never commit `train.csv`, `test.csv`, `predictions.csv`, OOF files or other CSVs.
- `project_id`, `hours_spent` and target-derived columns are not model inputs.
- The script trains only from the provided files; no pretrained model files are
  needed.
