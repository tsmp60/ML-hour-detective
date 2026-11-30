# Suggested small commits

Run from the repository root. Do not commit CSV files.

1. `git add config.py model_config.json target_encoding.py && git commit -m "Add fold-safe smoothed target encoder"`
2. `git add predict.py && git commit -m "Use group-safe target means in LightGBM submission"`
3. `git add cv_worker.py train.py test_submission.py && git commit -m "Validate deployed target-encoded ensemble"`
4. `git add README.md AUDIT_REPORT.md VALIDATION_REPORT.md GITHUB_INSPIRATION.md TARGET_ENCODING_SCREEN.md && git commit -m "Document final model and validation evidence"`
5. `git add requirements.txt .gitignore && git commit -m "Finalize submission dependencies and hygiene"`

After the local validation succeeds, commit the measured `VALIDATION_REPORT.md`
update separately. Never add `*.csv`, `.venv/`, or generated files.
