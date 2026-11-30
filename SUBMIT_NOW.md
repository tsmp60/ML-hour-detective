# Submit the category-alpha candidate

1. Back up your existing repository.
2. Extract this project over the existing repository, preserving `.git`.
3. Install/check dependencies:

   ```bash
   pip install -r requirements.txt
   python check_environment.py
   ```
4. Run the local submission test:

   ```bash
   python test_submission.py
   ```

5. Commit the source/config/report changes and push to GitHub.
6. Create a new Haggle ship and record the new live RMSLE.

The current screenshot score is 0.7398. The category-specific-alpha change in
this package has not yet been submitted, so do not attribute a new leaderboard
score to it until Haggle evaluates the ship.
