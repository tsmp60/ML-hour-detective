# Code audit — 1 December 2026

## Confirmed submission-code defects

1. The checked-in `knn_model.py` had three independent problems: two misspelled feature names (`readme_headings_per_100_woeds` and `commit_per_active_day`), misspelled scikit-learn imports (`sklearn.pipline` / `make_pipline`), and the wrong `OneHotEncoder` keyword (`Sparse_output`). Because `predict.py` catches KNN exceptions and continues, the configured 5% KNN component could be skipped while a valid-looking `predictions.csv` was still produced. The local ZIP already included fixes for these KNN defects; they are retained here.

2. The uploaded ZIP's uncommitted `data_utils.py` ended immediately after checking for `project_id`. It never validated the target and never returned `(frame, target)`, so the exact uploaded ZIP could not run the predictor. This file has been restored from the complete committed version.

3. The original `test_submission.py` only checked the output file and row contract. Since `predict.py` deliberately falls back when a component fails, the test could pass while KNN, target encoding, or the bucket mixture had been skipped. The test now checks that configured components actually report successful execution, and checks category experts when the holdout contains eligible categories.

## What was not established

- No `train.csv` or `test.csv` was present in the uploaded ZIP. The project archive contains code and reports only.
- Therefore this audit did not run a real Haggle-data holdout, grouped cross-validation, or a score comparison. The fixes above improve correctness and make future validation stricter; they are **not evidence of a lower RMSLE**.
- The reported local holdout around 0.655 and live score 0.7398 differ substantially. This points to a validation/split-distribution mismatch that needs to be diagnosed against the official training rows. It is not valid to infer a winning architecture from the local holdout alone.

## Experiment priority once the official `train.csv` is available

1. Reproduce the current predictor's score under repeated duplicate-grouped CV and save per-row out-of-fold predictions.
2. Compare random grouped splits with stricter cohort holdouts by `project_category`, `primary_language`, `framework`, and `hosting_type`; quantify the live-like worst-cohort error rather than only the pooled mean.
3. Test whether the supplied `test.csv` feature distribution differs from the training distribution using a train-vs-test classifier. Only if a measurable shift exists, test fold-safe covariate weighting against the same held-out folds.
4. Tune ensemble weights from out-of-fold predictions, not from a single holdout or repeated leaderboard submissions. Keep any change only if it improves repeated folds and a separate holdout.

All model training should remain limited to Haggle's supplied `train.csv`; no external datasets, scraping, or project-owner lookups are needed or appropriate.
