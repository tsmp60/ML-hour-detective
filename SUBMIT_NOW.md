# Submit this project to Haggle

1. Back up your current project folder.
2. Extract this ZIP directly into your existing `ML hour detective` folder and
   allow it to overwrite the Python/configuration files. The ZIP deliberately
   does not contain `.git`, `.venv`, `train.csv`, or any other CSV file, so your
   Git history, environment and supplied data stay in place.
3. Run:

   ```bash
   python test_submission.py
   ```

   Confirm that every check says `PASS` and note the predictor runtime.
4. Commit the source changes. Never commit `train.csv`, `test.csv`,
   `predictions.csv`, or OOF CSVs.
5. Ship the repository using Haggle's usual process. Haggle invokes
   `python predict.py`; you do not need to run `train.py` during submission.

`python train.py --details` is optional, development-time validation. It runs
3 × 5 grouped folds and may take longer than 10 minutes. Haggle's 10-minute
limit applies to each `python predict.py` evaluation run.

## Model caution

The final predictor keeps the previous 75/25 LightGBM/CatBoost blend and adds
alpha-300 group-safe target means to LightGBM. The target-encoding research
screen was positive but small and used one LightGBM seed. The full updated
three-seed-plus-CatBoost CV result has not yet been measured; `train.py` now
runs that matching validation. The new predictor passed the local ship-check
harness in the build environment at 17.3 seconds, with diagnostic holdout
RMSLE 0.6610. Recheck on your own machine.
