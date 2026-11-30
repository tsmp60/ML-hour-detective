# Submission checklist — category-specialist build

1. Back up your repository.
2. Extract this package into your repository, replacing the updated source
   files. Keep your existing `.git` folder.
3. Keep `train.csv` and `test.csv` local; do not commit either file.
4. Install the direct dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Verify the environment:

   ```bash
   python check_environment.py
   ```

6. Run the submission check:

   ```bash
   python test_submission.py
   ```

7. Commit and push the source files, then create a new Haggle ship.

The latest predictor test with category specialists enabled passed all 8
checks in 24.9 seconds and scored 0.6555 on a local 678-row holdout. That is a
local diagnostic, not a Haggle leaderboard score. The new specialist blend
has not been submitted from this account and does not guarantee 0.7267.
