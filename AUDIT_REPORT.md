# Latest audit — category specialist refinement

- Kept the global ensemble and category blend weights unchanged.
- Added a configurable specialist-only target-encoding alpha map:
  `game=1000`, `app=300`, `tool=1000`.
- Updated `predict.py`, `cv_worker.py`, and `train.py` so production and local
  validation apply the same specialist alphas.
- Verified the new settings load from `model_config.json` and all Python files
  compile.
- `check_environment.py` found NumPy, pandas, SciPy, scikit-learn, LightGBM,
  and CatBoost available.
- Direct full predictor run: 678 rows, 30.2 seconds, RMSLE 0.654675; eight
  manual submission-contract checks passed.
- Paired five-fold grouped OOF on 3,131 rows: 0.664707 with alpha 300 for all
  specialists versus 0.664634 with the category-specific map.
- Two disjoint group-aware holdouts: 0.655108 -> 0.654675 (678 rows), and
  0.626518 -> 0.626341 (691 rows).
- Rejects this round: Ridge meta-stacking, category-language experts,
  three-seed category specialists, and per-category tree-size changes.
- User-provided latest live score is 0.7398; this candidate has not been shipped.

The `test_submission.py` subprocess wrapper stalled in the build sandbox.
The direct predictor completed and its eight output/data-contract checks were
run separately. The full parent CV orchestrator has also shown instability in
this sandbox; isolated folds were used for the completed paired five-fold OOF.
