# Applying the revised Hour Detective model

1. Back up your current project folder.
2. Extract `ML-hour-detective-improved.zip` into your existing project folder
   and allow it to overwrite the Python/configuration files. The archive does
   not contain `.git`, `.venv`, `train.csv`, `test.csv`, or prediction CSVs, so
   your Git history, environment, and competition data stay in place.
3. Run:

   ```bash
   python test_submission.py
   ```

   Confirm that all eight checks say `PASS`. In the build environment, the
   revised predictor took 27.1 seconds and the group-aware holdout RMSLE was
   0.6579. Your hardware and library versions may produce slightly different
   results.
4. Review the new `README.md` and `VALIDATION_REPORT.md`, commit the source
   changes, and keep all CSV data files out of Git.
5. Create a new Haggle ship from the updated repository. The actual GitHub
   repository is not changed by this ZIP; you must commit and push the revised
   files yourself before shipping.

`python train.py --repeats 1 --details` is optional development validation.
The included report contains one complete five-fold grouped OOF run. A full
3 × 5 repeat was not completed in this build environment.

## Model and score caution

The final model blends the existing CatBoost/three-seed LightGBM ensemble with
a probability-weighted three-expert model. The 50/50 blend improved pooled
five-fold OOF RMSLE from 0.65430 to 0.65251 and improved the separate 678-row
holdout from 0.66104 to 0.65787. These are local metrics, not Haggle public or
final scores. They do not guarantee reaching 0.7267 on the leaderboard.
