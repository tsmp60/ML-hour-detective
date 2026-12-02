"""Train and validate the baseline using one isolated worker per CV fold."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

from config import (
    CV_FOLDS,
    DEFAULT_CATBOOST_ITERATIONS,
    DEFAULT_CATBOOST_WEIGHT,
    DEFAULT_LIGHTGBM_ITERATIONS,
    DEFAULT_LIGHTGBM_SEEDS,
    DEFAULT_LIGHTGBM_WEIGHT,
    DEFAULT_LIGHTGBM_NUM_LEAVES,
    DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES,
    DEFAULT_LIGHTGBM_LEARNING_RATE,
    DEFAULT_LIGHTGBM_REG_LAMBDA,
    DEFAULT_LIGHTGBM_REG_ALPHA,
    DEFAULT_LIGHTGBM_MAX_BIN,
    DEFAULT_TARGET_ENCODING_ALPHA,
    DEFAULT_TARGET_ENCODING_INNER_FOLDS,
    DEFAULT_USE_TARGET_ENCODING,
    DEFAULT_USE_BUCKET_MIXTURE,
    DEFAULT_BUCKET_MIXTURE_WEIGHT,
    DEFAULT_BUCKET_CLASSIFIER_ITERATIONS,
    DEFAULT_BUCKET_EXPERT_ITERATIONS,
    DEFAULT_BUCKET_EXPERT_MIN_CHILD_SAMPLES,
    DEFAULT_BUCKET_THRESHOLDS,
    DEFAULT_USE_KNN_BLEND,
    DEFAULT_KNN_BLEND_WEIGHT,
    DEFAULT_KNN_NEIGHBORS,
    DEFAULT_KNN_CATEGORY_SCALE,
    DEFAULT_CLEAN_TREE_FEATURES,
    DEFAULT_USE_CATEGORY_EXPERTS,
    DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHT,
    DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS,
    DEFAULT_CATEGORY_EXPERT_ITERATIONS,
    DEFAULT_CATEGORY_EXPERT_SEED,
    DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS,
    DEFAULT_CATEGORY_EXPERT_MIN_TRAIN_ROWS,
    DEFAULT_CATEGORY_EXPERT_CATEGORIES,
    DEFAULT_USE_HOST_EXPERTS,
    DEFAULT_HOST_EXPERT_BLEND_WEIGHT,
    DEFAULT_HOST_EXPERT_ITERATIONS,
    DEFAULT_HOST_EXPERT_SEED,
    DEFAULT_HOST_EXPERT_TARGET_ENCODING_ALPHA,
    DEFAULT_HOST_EXPERT_MIN_TRAIN_ROWS,
    DEFAULT_HOST_EXPERT_CATEGORIES,
    ID_COLUMN,
    MAX_TARGET_HOURS,
    RANDOM_SEED,
    ROOT,
)


def _split_seed(repeat_index: int) -> int:
    return RANDOM_SEED + repeat_index * 1009


def _run_fold(repeat_index: int, fold: int, output_path: Path) -> None:
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
        }
    )
    command = [
        sys.executable,
        str(ROOT / "cv_worker.py"),
        "--fold", str(fold),
        "--repeat", str(repeat_index),
        "--seed", str(_split_seed(repeat_index)),
        "--model-seed", str(RANDOM_SEED),
        "--output", str(output_path),
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Fold worker failed (repeat {repeat_index + 1}, fold {fold}).\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)


def _rmsle_from_log(np, actual_log, predicted_log: object) -> float:
    actual = np.asarray(actual_log, dtype=float)
    predicted = np.asarray(predicted_log, dtype=float)
    predicted = np.clip(predicted, 0.0, np.log1p(MAX_TARGET_HOURS))
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def _log_prediction_to_hours(np, predicted_log: object):
    values = np.clip(np.asarray(predicted_log, dtype=float), 0.0, np.log1p(MAX_TARGET_HOURS))
    return np.clip(np.expm1(values), 0.0, MAX_TARGET_HOURS)


def _write_validation_report(results: dict, path: Path) -> None:
    fold_lines = "\n".join(
        f"- Repeat {fold['repeat']}, fold {fold['fold']}: "
        f"CatBoost {fold['catboost_rmsle']:.5f}; "
        f"three-seed LightGBM {fold['lightgbm_rmsle']:.5f}; "
        f"bucket mixture {fold['bucket_rmsle']:.5f}; "
        f"base blend {fold['base_ensemble_rmsle']:.5f}; "
        f"tree blend {fold['tree_ensemble_rmsle']:.5f}; "
        f"KNN member {fold['knn_rmsle']:.5f}; "
        f"category specialist {fold['category_coverage']} rows; "
        f"host specialist {fold['host_coverage']} rows; "
        f"final blend {fold['ensemble_rmsle']:.5f}"
        for fold in results["folds"]
    )
    report = f"""# ML — Hour Detective validation report

## Validation results

- **Blended OOF RMSLE:** {results['ensemble_rmsle']:.5f}
- **Blended fold mean ± sample SD:** {results['fold_mean']:.5f} ± {results['fold_sd']:.5f}
- **Three-expert mixture OOF RMSLE:** {results['bucket_rmsle']:.5f}
- **Original CatBoost/LightGBM blend OOF RMSLE:** {results['base_ensemble_rmsle']:.5f}
- **Tree ensemble (base + bucket) OOF RMSLE:** {results['tree_ensemble_rmsle']:.5f}
- **KNN member OOF RMSLE:** {results['knn_rmsle']:.5f}
- **KNN blend weight:** {results['knn_blend_weight']:.3f}
- **Category-specialist OOF RMSLE on covered rows:** {results['category_expert_rmsle']:.5f}
- **Category-specialist coverage:** {results['category_expert_coverage']:,} / {results['rows']:,} rows
- **Category-specialist blend weight:** {results['category_expert_blend_weight']:.3f}
- **Hosting-specialist OOF RMSLE on covered rows:** {results['host_expert_rmsle']:.5f}
- **Hosting-specialist coverage:** {results['host_expert_coverage']:,} / {results['rows']:,} rows
- **Hosting-specialist blend weight:** {results['host_expert_blend_weight']:.3f}
- **LightGBM OOF RMSLE:** {results['lightgbm_rmsle']:.5f}
- **CatBoost OOF RMSLE:** {results['catboost_rmsle']:.5f}
- **Median baseline RMSLE:** {results['baseline_rmsle']:.5f}
- **Deployed blend weight:** CatBoost {results['catboost_weight']:.3f}; LightGBM {results['lightgbm_weight']:.3f}
- **Three-expert blend weight:** {results['bucket_mixture_weight']:.3f}
- **Validation repetitions:** {results['repeats']} × {CV_FOLDS}-fold grouped CV

Lower RMSLE is better. These are local cross-validation results, not a Haggle
leaderboard score or a guarantee about the hidden projects. Repeated fold scores
are paired because all models use the same splits within each repetition.

## Validation design

- `StratifiedGroupKFold` with deterministic, different split seeds per repetition.
- Exact duplicate model-input rows remain together in each validation split.
- Fixed iteration counts; no scored fold is used for early stopping.
- The same three LightGBM seeds are averaged in every fold.
- CatBoost and LightGBM receive the same training and validation rows.
- The base model uses the fixed 0.25 CatBoost / 0.75 LightGBM blend. The final
  prediction blends that base model with a three-expert LightGBM mixture,
  then adds a small 5% nearest-neighbour member and applies category-specific
  specialist weights to game, app and tool rows, then adds a 15% hosting-type
  specialist blend for custom, GitHub Pages, GitHub repository, itch, Vercel,
  and Hack Club hosting families. Rare/unseen hosting types retain the global
  prediction.
- A small KNN member uses 15 preselected numeric features plus downweighted
  one-hot project categories, with robust scaling and distance weighting.
- The classifier routes projects into `<10`, `10–<30`, and `>=30` hour ranges;
  each expert predicts continuous `log1p(hours_spent)`. The classifier uses
  training labels derived from `hours_spent`; `hours_bucket` is never a feature.
- Three additional LightGBM specialists are trained only on `game`, `app`, and
  `tool` training rows. Their category-specific blend weights are 20%, 10%,
  and 10%; `website` and smaller/unseen categories use the global prediction.
- Six additional LightGBM specialists are trained only on well-represented
  hosting families (`custom`, `github-pages`, `github-repo`, `itch`, `vercel`,
  and `hack-club`). Each contributes 15% on its own family; rare/unseen hosts
  retain the previous blend. This layer was tested on three grouped split
  setups before deployment.
- Specialist target-encoding smoothing is category-specific: `game` 1000,
  `app` 300, and `tool` 1000. The global LightGBM target-encoding alpha remains
  300. These values are recorded in `model_config.json`.
- LightGBM also receives 11 inner-fold, group-safe smoothed target-mean
  features; CatBoost and the three experts retain the original feature matrix.
- The target is `log1p(hours_spent)`, which matches RMSLE for non-negative values.
- Identifier and target-derived columns are excluded from model inputs.
- Constant columns, exact duplicate columns, and redundant `__log1p` copies are
  removed using training-fold rows only; the retained schema is applied unchanged
  to validation/test rows. CatBoost and LightGBM are trained on the same cleaned
  tree schema, while CatBoost retains native categorical features.

### Fold-level scores

{fold_lines}

## Model design

- CatBoost handles categorical project metadata and non-linear interactions.
- LightGBM is the main model; three deterministic runs are averaged.
- The three-expert mixture specializes on low-, medium-, and high-hour projects;
  classifier probabilities combine the experts instead of making a hard route.
- Engineered numeric ratios and author-history ordinal features remain enabled.
- Predictions are clipped to the documented 140.7-hour target cap.
- `predict.py` retrains from the supplied `train.csv` and does not need internet
  access or pre-trained model binaries.

## Limitations

The training set contains 4,500 rows and has a strongly right-skewed target.
Grouped validation reduces duplicate leakage but cannot guarantee that the
hidden projects have the same distribution. The live leaderboard is a small,
noisy sample and must not be used as the model-selection objective.

No external datasets, scraping, owner lookups, competitor code, or competitor
predictions are used.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate the ML Hour Detective ensemble.")
    parser.add_argument("--details", action="store_true", help="show fold-level diagnostics")
    parser.add_argument("--repeats", type=int, default=3, help="number of 5-fold grouped CV repetitions")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 3:
        raise ValueError("--repeats must be between 1 and 3")

    started = time.perf_counter()
    knn_blend_weight = DEFAULT_KNN_BLEND_WEIGHT if DEFAULT_USE_KNN_BLEND else 0.0
    worker_outputs: list[tuple[int, int, Path]] = []
    print("ML training started", flush=True)
    print(f"  Running {args.repeats} × {CV_FOLDS} isolated fold workers...", flush=True)

    # Keep the orchestrator light: scientific/boosting libraries are imported
    # only after every worker has exited.
    with tempfile.TemporaryDirectory(prefix="hour_detective_cv_") as temp:
        temp_dir = Path(temp)
        for repeat_index in range(args.repeats):
            for fold in range(1, CV_FOLDS + 1):
                out = temp_dir / f"repeat_{repeat_index + 1}_fold_{fold}.npz"
                print(f"  Repeat {repeat_index + 1}/{args.repeats}, fold {fold}/{CV_FOLDS}...", flush=True)
                _run_fold(repeat_index, fold, out)
                worker_outputs.append((repeat_index, fold, out))

        import numpy as np
        import pandas as pd
        from data_utils import load_training_data
        from features import clean_tree_feature_schema, make_features

        train_frame, target_hours = load_training_data(ROOT / "train.csv")
        if (target_hours > MAX_TARGET_HOURS).any():
            raise ValueError(f"Training target exceeds the official {MAX_TARGET_HOURS}-hour cap.")
        target_log = np.log1p(target_hours)
        features, feature_categories = make_features(train_frame)
        if DEFAULT_CLEAN_TREE_FEATURES:
            features, _, feature_categories, dropped_tree_features = clean_tree_feature_schema(
                features, None, feature_categories
            )
            print(
                f"  Tree feature cleanup: {features.shape[1]} retained; "
                f"{len(dropped_tree_features)} removed.",
                flush=True,
            )
        cat_sum = np.zeros(len(train_frame), dtype=float)
        lgb_sum = np.zeros(len(train_frame), dtype=float)
        bucket_sum = np.zeros(len(train_frame), dtype=float)
        knn_sum = np.zeros(len(train_frame), dtype=float)
        category_sum = np.zeros(len(train_frame), dtype=float)
        category_count = np.zeros(len(train_frame), dtype=np.int16)
        host_sum = np.zeros(len(train_frame), dtype=float)
        host_count = np.zeros(len(train_frame), dtype=np.int16)
        pred_count = np.zeros(len(train_frame), dtype=np.int16)
        cat_importances: list[np.ndarray] = []
        lgb_importances: list[np.ndarray] = []
        bucket_importances: list[np.ndarray] = []
        folds: list[dict] = []

        for repeat_index, fold, out in worker_outputs:
            with np.load(out, allow_pickle=False) as data:
                valid_idx = data["valid_idx"].astype(int)
                y_valid = data["y_valid"].astype(float)
                cat_pred = data["cat_pred"].astype(float)
                lgb_pred = data["lgb_pred"].astype(float)
                bucket_pred = data["bucket_pred"].astype(float)
                knn_pred = data["knn_pred"].astype(float)
                category_pred = data["category_pred"].astype(float)
                host_pred = data["host_pred"].astype(float)
                cat_importances.append(data["cat_importance"].astype(float))
                lgb_importances.append(data["lgb_importance"].astype(float))
                bucket_importances.append(data["bucket_importance"].astype(float))
                cat_feature_names = data["cat_feature_names"].astype(str)
                lgb_feature_names = data["lgb_feature_names"].astype(str)
                bucket_feature_names = data["bucket_feature_names"].astype(str)
            if not np.allclose(y_valid, target_log[valid_idx], atol=1e-6):
                raise RuntimeError("Worker validation targets do not match the parent dataset.")
            cat_sum[valid_idx] += cat_pred
            lgb_sum[valid_idx] += lgb_pred
            bucket_sum[valid_idx] += bucket_pred
            knn_sum[valid_idx] += knn_pred
            pred_count[valid_idx] += 1
            category_mask = np.isfinite(category_pred)
            category_sum[valid_idx[category_mask]] += category_pred[category_mask]
            category_count[valid_idx[category_mask]] += 1
            host_mask = np.isfinite(host_pred)
            host_sum[valid_idx[host_mask]] += host_pred[host_mask]
            host_count[valid_idx[host_mask]] += 1
            base_ensemble_pred = (
                DEFAULT_CATBOOST_WEIGHT * cat_pred
                + DEFAULT_LIGHTGBM_WEIGHT * lgb_pred
            )
            tree_ensemble_pred = (
                (1.0 - DEFAULT_BUCKET_MIXTURE_WEIGHT) * base_ensemble_pred
                + DEFAULT_BUCKET_MIXTURE_WEIGHT * bucket_pred
            )
            ensemble_pred = (
                (1.0 - knn_blend_weight) * tree_ensemble_pred
                + knn_blend_weight * knn_pred
            )
            category_blended_pred = ensemble_pred.copy()
            category_values = (
                features.iloc[valid_idx]["project_category"]
                .fillna("__MISSING__").astype(str).to_numpy()
            )
            category_weight_map = (
                DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS if DEFAULT_USE_CATEGORY_EXPERTS else {}
            )
            row_category_weights = np.asarray(
                [category_weight_map.get(value, DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHT)
                 for value in category_values],
                dtype=float,
            )
            category_blended_pred[category_mask] = (
                (1.0 - row_category_weights[category_mask]) * ensemble_pred[category_mask]
                + row_category_weights[category_mask] * category_pred[category_mask]
            )
            host_blended_pred = category_blended_pred.copy()
            host_mask = np.isfinite(host_pred) & DEFAULT_USE_HOST_EXPERTS
            host_weight = DEFAULT_HOST_EXPERT_BLEND_WEIGHT if DEFAULT_USE_HOST_EXPERTS else 0.0
            host_blended_pred[host_mask] = (
                (1.0 - host_weight) * host_blended_pred[host_mask]
                + host_weight * host_pred[host_mask]
            )
            folds.append(
                {
                    "repeat": repeat_index + 1,
                    "fold": fold,
                    "rows": int(len(valid_idx)),
                    "catboost_rmsle": _rmsle_from_log(np, y_valid, cat_pred),
                    "lightgbm_rmsle": _rmsle_from_log(np, y_valid, lgb_pred),
                    "bucket_rmsle": _rmsle_from_log(np, y_valid, bucket_pred),
                    "base_ensemble_rmsle": _rmsle_from_log(np, y_valid, base_ensemble_pred),
                    "tree_ensemble_rmsle": _rmsle_from_log(np, y_valid, tree_ensemble_pred),
                    "knn_rmsle": _rmsle_from_log(np, y_valid, knn_pred),
                    "category_coverage": int(category_mask.sum()),
                    "host_coverage": int(host_mask.sum()),
                    "ensemble_without_category_rmsle": _rmsle_from_log(np, y_valid, ensemble_pred),
                    "ensemble_without_host_rmsle": _rmsle_from_log(np, y_valid, category_blended_pred),
                    "ensemble_rmsle": _rmsle_from_log(np, y_valid, host_blended_pred),
                }
            )

    if not np.all(pred_count == args.repeats):
        raise RuntimeError("Every row must receive exactly one OOF prediction per repeat.")
    oof_cat = cat_sum / pred_count
    oof_lgb = lgb_sum / pred_count
    oof_bucket = bucket_sum / pred_count
    oof_knn = knn_sum / pred_count
    base_blended_oof = DEFAULT_CATBOOST_WEIGHT * oof_cat + DEFAULT_LIGHTGBM_WEIGHT * oof_lgb
    tree_blended_oof = (
        (1.0 - DEFAULT_BUCKET_MIXTURE_WEIGHT) * base_blended_oof
        + DEFAULT_BUCKET_MIXTURE_WEIGHT * oof_bucket
    )
    global_blended_oof = (
        (1.0 - knn_blend_weight) * tree_blended_oof
        + knn_blend_weight * oof_knn
    )
    category_mask = category_count > 0
    category_oof = np.full(len(train_frame), np.nan, dtype=float)
    category_oof[category_mask] = category_sum[category_mask] / category_count[category_mask]
    if DEFAULT_USE_CATEGORY_EXPERTS:
        if np.any(category_count[category_mask] != args.repeats):
            raise RuntimeError("Category-specialist predictions are missing from one or more CV repeats.")
        category_weight_map = DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS
    else:
        category_weight_map = {}
    all_category_values = (
        features["project_category"].fillna("__MISSING__").astype(str).to_numpy()
    )
    all_category_weights = np.asarray(
        [category_weight_map.get(value, DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHT)
         for value in all_category_values],
        dtype=float,
    )
    blended_oof = global_blended_oof.copy()
    blended_oof[category_mask] = (
        (1.0 - all_category_weights[category_mask]) * global_blended_oof[category_mask]
        + all_category_weights[category_mask] * category_oof[category_mask]
    )
    host_mask = host_count > 0
    host_oof = np.full(len(train_frame), np.nan, dtype=float)
    host_oof[host_mask] = host_sum[host_mask] / host_count[host_mask]
    if DEFAULT_USE_HOST_EXPERTS:
        if np.any(host_count[host_mask] != args.repeats):
            raise RuntimeError("Hosting-specialist predictions are missing from one or more CV repeats.")
        host_weight = float(DEFAULT_HOST_EXPERT_BLEND_WEIGHT)
    else:
        host_weight = 0.0
    host_blended_oof = blended_oof.copy()
    host_blended_oof[host_mask] = (
        (1.0 - host_weight) * blended_oof[host_mask]
        + host_weight * host_oof[host_mask]
    )
    blended_oof = host_blended_oof
    category_weight = (
        float(np.mean(all_category_weights[category_mask])) if category_mask.any() else 0.0
    )
    global_median = np.log1p(np.median(target_hours))
    baseline_score = float(np.sqrt(np.mean(np.square(target_log - global_median))))
    fold_scores = np.asarray([f["ensemble_rmsle"] for f in folds], dtype=float)
    results = {
        "rows": int(len(train_frame)),
        "features": int(len(features.columns)),
        "tree_feature_cleanup_enabled": bool(DEFAULT_CLEAN_TREE_FEATURES),
        "lightgbm_features": int(len(lgb_feature_names)),
        "target_encoding_enabled": bool(DEFAULT_USE_TARGET_ENCODING),
        "target_encoding_alpha": float(DEFAULT_TARGET_ENCODING_ALPHA),
        "categorical_features": 7,
        "repeats": int(args.repeats),
        "baseline_rmsle": baseline_score,
        "catboost_rmsle": _rmsle_from_log(np, target_log, oof_cat),
        "lightgbm_rmsle": _rmsle_from_log(np, target_log, oof_lgb),
        "bucket_rmsle": _rmsle_from_log(np, target_log, oof_bucket),
        "base_ensemble_rmsle": _rmsle_from_log(np, target_log, base_blended_oof),
        "tree_ensemble_rmsle": _rmsle_from_log(np, target_log, tree_blended_oof),
        "knn_rmsle": _rmsle_from_log(np, target_log, oof_knn),
        "knn_blend_weight": float(knn_blend_weight),
        "category_expert_rmsle": (
            _rmsle_from_log(np, target_log[category_mask], category_oof[category_mask])
            if category_mask.any() else float("nan")
        ),
        "category_expert_coverage": int(category_mask.sum()),
        "category_expert_blend_weight": float(category_weight),
        "category_expert_blend_weights": dict(DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS),
        "host_expert_rmsle": (
            _rmsle_from_log(np, target_log[host_mask], host_oof[host_mask])
            if host_mask.any() else float("nan")
        ),
        "host_expert_coverage": int(host_mask.sum()),
        "host_expert_blend_weight": float(host_weight),
        "host_expert_categories": list(DEFAULT_HOST_EXPERT_CATEGORIES),
        "category_expert_target_encoding_alphas": dict(DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS),
        "ensemble_rmsle": _rmsle_from_log(np, target_log, blended_oof),
        "fold_mean": float(np.mean(fold_scores)),
        "fold_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
        "catboost_weight": float(DEFAULT_CATBOOST_WEIGHT),
        "lightgbm_weight": float(DEFAULT_LIGHTGBM_WEIGHT),
        "bucket_mixture_weight": float(DEFAULT_BUCKET_MIXTURE_WEIGHT),
        "catboost_iterations": int(DEFAULT_CATBOOST_ITERATIONS),
        "lightgbm_iterations": int(DEFAULT_LIGHTGBM_ITERATIONS),
        "lightgbm_seeds": [int(seed) for seed in DEFAULT_LIGHTGBM_SEEDS],
        "bucket_classifier_iterations": int(DEFAULT_BUCKET_CLASSIFIER_ITERATIONS),
        "bucket_expert_iterations": [int(value) for value in DEFAULT_BUCKET_EXPERT_ITERATIONS],
        "bucket_expert_min_child_samples": [int(value) for value in DEFAULT_BUCKET_EXPERT_MIN_CHILD_SAMPLES],
        "bucket_thresholds": [float(value) for value in DEFAULT_BUCKET_THRESHOLDS],
        "folds": folds,
    }

    model_config = {
        "catboost_iterations": int(DEFAULT_CATBOOST_ITERATIONS),
        "lightgbm_iterations": int(DEFAULT_LIGHTGBM_ITERATIONS),
        "lightgbm_num_leaves": int(DEFAULT_LIGHTGBM_NUM_LEAVES),
        "lightgbm_min_child_samples": int(DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES),
        "lightgbm_learning_rate": float(DEFAULT_LIGHTGBM_LEARNING_RATE),
        "lightgbm_reg_lambda": float(DEFAULT_LIGHTGBM_REG_LAMBDA),
        "lightgbm_reg_alpha": float(DEFAULT_LIGHTGBM_REG_ALPHA),
        "lightgbm_max_bin": int(DEFAULT_LIGHTGBM_MAX_BIN),
        "catboost_weight": float(DEFAULT_CATBOOST_WEIGHT),
        "lightgbm_weight": float(DEFAULT_LIGHTGBM_WEIGHT),
        "lightgbm_seeds": [int(seed) for seed in DEFAULT_LIGHTGBM_SEEDS],
        "catboost_seed": int(RANDOM_SEED),
        "random_seed": int(RANDOM_SEED),
        "target_cap_hours": float(MAX_TARGET_HOURS),
        "target_transform": "log1p",
        "validation_folds": int(CV_FOLDS),
        "validation_repeats": int(args.repeats),
        "validation_method": "repeated_stratified_group_cv_exact_duplicate_groups",
        "use_target_encoding": bool(DEFAULT_USE_TARGET_ENCODING),
        "target_encoding_alpha": float(DEFAULT_TARGET_ENCODING_ALPHA),
        "target_encoding_inner_folds": int(DEFAULT_TARGET_ENCODING_INNER_FOLDS),
        "use_bucket_mixture": bool(DEFAULT_USE_BUCKET_MIXTURE),
        "bucket_mixture_weight": float(DEFAULT_BUCKET_MIXTURE_WEIGHT),
        "bucket_classifier_iterations": int(DEFAULT_BUCKET_CLASSIFIER_ITERATIONS),
        "bucket_expert_iterations": [int(value) for value in DEFAULT_BUCKET_EXPERT_ITERATIONS],
        "bucket_expert_min_child_samples": [int(value) for value in DEFAULT_BUCKET_EXPERT_MIN_CHILD_SAMPLES],
        "bucket_thresholds": [float(value) for value in DEFAULT_BUCKET_THRESHOLDS],
        "use_knn_blend": bool(DEFAULT_USE_KNN_BLEND),
        "knn_blend_weight": float(knn_blend_weight),
        "knn_neighbors": int(DEFAULT_KNN_NEIGHBORS),
        "knn_category_scale": float(DEFAULT_KNN_CATEGORY_SCALE),
        "clean_tree_features": bool(DEFAULT_CLEAN_TREE_FEATURES),
        "use_category_experts": bool(DEFAULT_USE_CATEGORY_EXPERTS),
        "category_expert_blend_weight": float(DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHT),
        "category_expert_blend_weights": dict(DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS),
        "category_expert_iterations": int(DEFAULT_CATEGORY_EXPERT_ITERATIONS),
        "category_expert_seed": int(DEFAULT_CATEGORY_EXPERT_SEED),
        "category_expert_target_encoding_alphas": dict(DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS),
        "category_expert_min_train_rows": int(DEFAULT_CATEGORY_EXPERT_MIN_TRAIN_ROWS),
        "category_expert_categories": list(DEFAULT_CATEGORY_EXPERT_CATEGORIES),
        "use_host_experts": bool(DEFAULT_USE_HOST_EXPERTS),
        "host_expert_blend_weight": float(host_weight),
        "host_expert_iterations": int(DEFAULT_HOST_EXPERT_ITERATIONS),
        "host_expert_seed": int(DEFAULT_HOST_EXPERT_SEED),
        "host_expert_target_encoding_alpha": float(DEFAULT_HOST_EXPERT_TARGET_ENCODING_ALPHA),
        "host_expert_min_train_rows": int(DEFAULT_HOST_EXPERT_MIN_TRAIN_ROWS),
        "host_expert_categories": list(DEFAULT_HOST_EXPERT_CATEGORIES),
    }
    (ROOT / "model_config.json").write_text(json.dumps(model_config, indent=2) + "\n", encoding="utf-8")
    (ROOT / "validation_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # CatBoost and bucket experts use base features; LightGBM additionally
    # uses 11 inner-fold target-mean features. Align importances by name.
    if not np.array_equal(cat_feature_names, features.columns.astype(str).to_numpy()):
        raise RuntimeError("CatBoost feature names changed between validation workers.")
    if not np.array_equal(bucket_feature_names, cat_feature_names):
        raise RuntimeError("Bucket expert feature names changed between validation workers.")
    all_feature_names = list(dict.fromkeys(
        cat_feature_names.tolist() + lgb_feature_names.tolist() + bucket_feature_names.tolist()
    ))
    cat_imp_raw = np.mean(np.vstack(cat_importances), axis=0)
    lgb_imp_raw = np.mean(np.vstack(lgb_importances), axis=0)
    bucket_imp_raw = np.mean(np.vstack(bucket_importances), axis=0)
    cat_imp_map = dict(zip(cat_feature_names.tolist(), cat_imp_raw.tolist()))
    lgb_imp_map = dict(zip(lgb_feature_names.tolist(), lgb_imp_raw.tolist()))
    bucket_imp_map = dict(zip(bucket_feature_names.tolist(), bucket_imp_raw.tolist()))
    feature_names = np.asarray(all_feature_names, dtype=str)
    cat_imp = np.asarray([cat_imp_map.get(name, 0.0) for name in all_feature_names], dtype=float)
    lgb_imp = np.asarray([lgb_imp_map.get(name, 0.0) for name in all_feature_names], dtype=float)
    bucket_imp = np.asarray([bucket_imp_map.get(name, 0.0) for name in all_feature_names], dtype=float)
    cat_norm = cat_imp / max(float(cat_imp.sum()), 1e-12)
    lgb_norm = lgb_imp / max(float(lgb_imp.sum()), 1e-12)
    bucket_norm = bucket_imp / max(float(bucket_imp.sum()), 1e-12)
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "catboost_importance": cat_imp,
            "lightgbm_importance": lgb_imp,
            "bucket_mixture_importance": bucket_imp,
            "combined_importance": (
                (1.0 - DEFAULT_BUCKET_MIXTURE_WEIGHT)
                * (DEFAULT_CATBOOST_WEIGHT * cat_norm + DEFAULT_LIGHTGBM_WEIGHT * lgb_norm)
                + DEFAULT_BUCKET_MIXTURE_WEIGHT * bucket_norm
            ),
        }
    ).sort_values("combined_importance", ascending=False)
    importance.to_csv(ROOT / "feature_importance.csv", index=False)
    pd.DataFrame(
        {
            ID_COLUMN: train_frame[ID_COLUMN].astype(str),
            "actual_hours": target_hours,
            "catboost_predicted_hours": _log_prediction_to_hours(np, oof_cat),
            "lightgbm_predicted_hours": _log_prediction_to_hours(np, oof_lgb),
            "bucket_mixture_predicted_hours": _log_prediction_to_hours(np, oof_bucket),
            "knn_predicted_hours": _log_prediction_to_hours(np, oof_knn),
            "tree_ensemble_predicted_hours": _log_prediction_to_hours(np, tree_blended_oof),
            "global_blended_oof_predicted_hours": _log_prediction_to_hours(np, global_blended_oof),
            "category_specialist_predicted_hours": _log_prediction_to_hours(np, category_oof),
            "host_specialist_predicted_hours": _log_prediction_to_hours(np, host_oof),
            "blended_oof_predicted_hours": _log_prediction_to_hours(np, blended_oof),
        }
    ).to_csv(ROOT / "oof_predictions.csv", index=False)
    _write_validation_report(results, ROOT / "VALIDATION_REPORT.md")

    mm, ss = divmod(int(time.perf_counter() - started), 60)
    print()
    print("╭────────────────────────────────────────────────────╮")
    print("│             ML · HOUR DETECTIVE TRAINING             │")
    print("╰────────────────────────────────────────────────────╯")
    print(f"  Grouped CV repetitions          {args.repeats} × {CV_FOLDS}")
    print(f"  CatBoost OOF RMSLE              {results['catboost_rmsle']:.5f}")
    print(f"  LightGBM OOF RMSLE              {results['lightgbm_rmsle']:.5f}")
    print(f"  Bucket mixture OOF RMSLE        {results['bucket_rmsle']:.5f}")
    print(f"  Base ensemble OOF RMSLE         {results['base_ensemble_rmsle']:.5f}")
    print(f"  Tree ensemble OOF RMSLE         {results['tree_ensemble_rmsle']:.5f}")
    print(f"  KNN member OOF RMSLE            {results['knn_rmsle']:.5f}")
    print(f"  Hosting expert OOF RMSLE        {results['host_expert_rmsle']:.5f}")
    print(f"  Hosting expert coverage         {results['host_expert_coverage']:,} rows")
    print(f"  Final blended OOF RMSLE         {results['ensemble_rmsle']:.5f}")
    print(f"  Fold mean ± sample SD           {results['fold_mean']:.5f} ± {results['fold_sd']:.5f}")
    print(f"  Projects                        {results['rows']:,}")
    print(f"  LightGBM features                {results['lightgbm_features']}")
    print(f"  Training time                   {mm:02d}:{ss:02d}")
    print("  Haggle prediction script        READY")
    print("  Local validation is not a leaderboard result.")
    print("  Next step: python test_submission.py\n")
    if args.details:
        for fold in folds:
            print(
                f"  Repeat {fold['repeat']} fold {fold['fold']}: "
                f"Cat={fold['catboost_rmsle']:.5f}, "
                f"LGB={fold['lightgbm_rmsle']:.5f}, "
                f"Bucket={fold['bucket_rmsle']:.5f}, "
                f"Blend={fold['ensemble_rmsle']:.5f}"
            )


if __name__ == "__main__":
    main()
