"""One-fold validation worker; a fresh process avoids repeated OpenMP model-fit stalls."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from config import (
    DEFAULT_CATBOOST_ITERATIONS,
    DEFAULT_LIGHTGBM_ITERATIONS,
    DEFAULT_LIGHTGBM_SEEDS,
    DEFAULT_LIGHTGBM_NUM_LEAVES,
    DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES,
    DEFAULT_LIGHTGBM_LEARNING_RATE,
    DEFAULT_LIGHTGBM_REG_LAMBDA,
    DEFAULT_LIGHTGBM_REG_ALPHA,
    DEFAULT_LIGHTGBM_MAX_BIN,
    DEFAULT_TARGET_ENCODING_ALPHA,
    DEFAULT_TARGET_ENCODING_INNER_FOLDS,
    DEFAULT_BUCKET_CLASSIFIER_ITERATIONS,
    DEFAULT_BUCKET_EXPERT_ITERATIONS,
    DEFAULT_BUCKET_EXPERT_MIN_CHILD_SAMPLES,
    DEFAULT_BUCKET_THRESHOLDS,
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
    RANDOM_SEED,
    MAX_TARGET_HOURS,
)
from data_utils import load_training_data
from features import make_features, clean_tree_feature_schema, to_lightgbm_categories
from knn_model import KNN_NUMERIC_FEATURES, build_knn_preprocessor, build_knn_regressor
from models import (
    build_bucket_classifier,
    build_bucket_expert,
    build_catboost,
    build_lightgbm,
)
from target_encoding import add_fold_safe_encodings, make_group_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=42)
    clean_group = parser.add_mutually_exclusive_group()
    clean_group.add_argument("--clean-features", dest="clean_features", action="store_true")
    clean_group.add_argument("--no-clean-features", dest="clean_features", action="store_false")
    parser.set_defaults(clean_features=DEFAULT_CLEAN_TREE_FEATURES)
    parser.add_argument("--allow-duplicates", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame, target_hours = load_training_data(Path(__file__).resolve().parent / "train.csv")
    target_log = np.log1p(target_hours)
    features, categorical = make_features(frame)
    strata = pd.qcut(
        pd.Series(target_log).rank(method="first"),
        q=8,
        labels=False,
        duplicates="drop",
    ).to_numpy()
    groups = pd.util.hash_pandas_object(features, index=False).to_numpy(dtype="uint64")
    if args.allow_duplicates:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(args.seed))
        splits = list(splitter.split(features, strata))
    else:
        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=int(args.seed),
        )
        splits = list(splitter.split(features, strata, groups=groups))
    if not 1 <= args.fold <= len(splits):
        raise ValueError("fold must be in 1..5")
    train_idx, valid_idx = splits[args.fold - 1]
    x_train = features.iloc[train_idx]
    x_valid = features.iloc[valid_idx]
    if args.clean_features:
        x_train, x_valid, categorical, dropped_features = clean_tree_feature_schema(
            x_train, x_valid, categorical
        )
    else:
        dropped_features = []
    y_train = target_log[train_idx]
    y_valid = target_log[valid_idx]

    print(
        f"repeat={args.repeat + 1} fold={args.fold}/5 "
        f"train={len(train_idx)} valid={len(valid_idx)}",
        flush=True,
    )

    cap_log = float(np.log1p(MAX_TARGET_HOURS))
    cat_model = build_catboost(DEFAULT_CATBOOST_ITERATIONS, args.model_seed)
    cat_model.fit(x_train, y_train, cat_features=categorical, verbose=False)
    cat_pred = np.clip(cat_model.predict(x_valid), 0.0, cap_log)
    cat_importance = cat_model.get_feature_importance().astype(np.float32)
    del cat_model
    gc.collect()

    lgb_x_train, lgb_x_valid = add_fold_safe_encodings(
        x_train,
        y_train,
        x_valid,
        groups[train_idx],
        alpha=DEFAULT_TARGET_ENCODING_ALPHA,
        include_pairs=True,
        add_target=True,
        add_frequency=False,
        inner_splits=DEFAULT_TARGET_ENCODING_INNER_FOLDS,
        # Match predict.py's final-training encoder seed.
        random_state=RANDOM_SEED,
    )
    lgb_train, lgb_valid = to_lightgbm_categories(
        lgb_x_train, lgb_x_valid, categorical
    )
    lgb_predictions = []
    lgb_importances = []
    for seed in DEFAULT_LIGHTGBM_SEEDS:
        model = build_lightgbm(
            DEFAULT_LIGHTGBM_ITERATIONS,
            seed,
            num_leaves=DEFAULT_LIGHTGBM_NUM_LEAVES,
            min_child_samples=DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES,
            learning_rate=DEFAULT_LIGHTGBM_LEARNING_RATE,
            reg_lambda=DEFAULT_LIGHTGBM_REG_LAMBDA,
            reg_alpha=DEFAULT_LIGHTGBM_REG_ALPHA,
            max_bin=DEFAULT_LIGHTGBM_MAX_BIN,
        )
        model.fit(lgb_train, y_train, categorical_feature=categorical)
        lgb_predictions.append(np.clip(model.predict(lgb_valid), 0.0, cap_log))
        lgb_importances.append(model.feature_importances_.astype(np.float32))
        del model
    lgb_pred = np.mean(np.vstack(lgb_predictions), axis=0)

    # Bucket labels are training targets only; neither hours_bucket nor
    # hours_spent is included in x_train/x_valid model features.
    bucket_train, bucket_valid = to_lightgbm_categories(
        x_train, x_valid, categorical
    )
    bucket_labels = np.digitize(
        np.expm1(y_train), np.asarray(DEFAULT_BUCKET_THRESHOLDS, dtype=float)
    ).astype("int8")
    classifier = build_bucket_classifier(DEFAULT_BUCKET_CLASSIFIER_ITERATIONS, RANDOM_SEED)
    classifier.fit(bucket_train, bucket_labels, categorical_feature=categorical)
    bucket_probabilities = classifier.predict_proba(bucket_valid)
    classifier_classes = np.asarray(classifier.classes_, dtype=int)
    bucket_importances = [classifier.feature_importances_.astype(np.float32)]
    del classifier
    gc.collect()

    expert_predictions = np.zeros((len(valid_idx), 3), dtype=float)
    for class_id in range(3):
        row_indices = np.flatnonzero(bucket_labels == class_id)
        if len(row_indices) < 20:
            raise RuntimeError(f"Hour range {class_id} has too few training rows.")
        expert = build_bucket_expert(
            DEFAULT_BUCKET_EXPERT_ITERATIONS[class_id],
            RANDOM_SEED,
            DEFAULT_BUCKET_EXPERT_MIN_CHILD_SAMPLES[class_id],
        )
        expert.fit(
            bucket_train.iloc[row_indices],
            y_train[row_indices],
            categorical_feature=categorical,
        )
        expert_predictions[:, class_id] = np.clip(expert.predict(bucket_valid), 0.0, cap_log)
        bucket_importances.append(expert.feature_importances_.astype(np.float32))
        del expert
        gc.collect()

    ordered_probabilities = np.zeros((len(valid_idx), 3), dtype=float)
    for probability_column, class_id in enumerate(classifier_classes):
        ordered_probabilities[:, class_id] = bucket_probabilities[:, probability_column]
    bucket_pred = np.sum(ordered_probabilities * expert_predictions, axis=1)
    bucket_importance = np.mean(np.vstack(bucket_importances), axis=0)

    # The KNN member uses the same fixed feature transform as predict.py.
    missing_knn = [column for column in KNN_NUMERIC_FEATURES if column not in x_train.columns]
    if missing_knn:
        raise RuntimeError(f"KNN numeric features are missing from CV fold: {missing_knn}")
    knn_preprocessor = build_knn_preprocessor(categorical, category_scale=0.35)
    knn_train = knn_preprocessor.fit_transform(x_train)
    knn_valid = knn_preprocessor.transform(x_valid)
    knn_model = build_knn_regressor(min(8, len(x_train)))
    knn_model.fit(knn_train, y_train)
    knn_pred = np.clip(knn_model.predict(knn_valid), 0.0, cap_log)
    del knn_preprocessor, knn_train, knn_valid, knn_model
    gc.collect()

    # One small LightGBM specialist per well-represented project category.
    # The specialist only predicts validation rows of its own category.
    # Other categories retain the global ensemble at aggregation time.
    category_pred = np.full(len(valid_idx), np.nan, dtype=float)
    if DEFAULT_USE_CATEGORY_EXPERTS and max(
        DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS.values(),
        default=DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHT,
    ) > 0:
        if "project_category" not in x_train.columns or "project_category" not in x_valid.columns:
            raise RuntimeError("project_category is required for category-specialist validation.")
        train_category_values = x_train["project_category"].astype(str).to_numpy()
        valid_category_values = x_valid["project_category"].astype(str).to_numpy()
        for category_value in DEFAULT_CATEGORY_EXPERT_CATEGORIES:
            category_train_rows = np.flatnonzero(train_category_values == category_value)
            category_valid_rows = np.flatnonzero(valid_category_values == category_value)
            if (
                len(category_valid_rows) == 0
                or len(category_train_rows) < DEFAULT_CATEGORY_EXPERT_MIN_TRAIN_ROWS
            ):
                continue
            category_x_train = x_train.iloc[category_train_rows]
            category_x_valid = x_valid.iloc[category_valid_rows]
            category_y_train = y_train[category_train_rows]
            category_groups = make_group_ids(category_x_train)
            category_lgb_train, category_lgb_valid = add_fold_safe_encodings(
                category_x_train,
                category_y_train,
                category_x_valid,
                category_groups,
                alpha=float(DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS.get(
                    category_value, DEFAULT_TARGET_ENCODING_ALPHA
                )),
                include_pairs=True,
                add_target=True,
                add_frequency=False,
                inner_splits=DEFAULT_TARGET_ENCODING_INNER_FOLDS,
                random_state=RANDOM_SEED,
            )
            category_lgb_train, category_lgb_valid = to_lightgbm_categories(
                category_lgb_train, category_lgb_valid, categorical
            )
            category_model = build_lightgbm(
                DEFAULT_CATEGORY_EXPERT_ITERATIONS,
                DEFAULT_CATEGORY_EXPERT_SEED,
            )
            category_model.fit(
                category_lgb_train,
                category_y_train,
                categorical_feature=categorical,
            )
            category_pred[category_valid_rows] = np.clip(
                category_model.predict(category_lgb_valid), 0.0, cap_log
            )
            del category_model, category_x_train, category_x_valid, category_y_train
            del category_groups, category_lgb_train, category_lgb_valid
            gc.collect()

    # Hosting-type specialists: mirror predict.py and only fit sufficiently
    # represented groups. Predictions are NaN for rare/unseen host types.
    host_pred = np.full(len(valid_idx), np.nan, dtype=float)
    if DEFAULT_USE_HOST_EXPERTS and DEFAULT_HOST_EXPERT_BLEND_WEIGHT > 0:
        train_host_values = x_train["hosting_type"].astype(str).to_numpy()
        valid_host_values = x_valid["hosting_type"].astype(str).to_numpy()
        for host_value in DEFAULT_HOST_EXPERT_CATEGORIES:
            host_train_rows = np.flatnonzero(train_host_values == host_value)
            host_valid_rows = np.flatnonzero(valid_host_values == host_value)
            if (
                len(host_valid_rows) == 0
                or len(host_train_rows) < DEFAULT_HOST_EXPERT_MIN_TRAIN_ROWS
            ):
                continue
            host_x_train = x_train.iloc[host_train_rows]
            host_x_valid = x_valid.iloc[host_valid_rows]
            host_y_train = y_train[host_train_rows]
            host_groups = make_group_ids(host_x_train)
            host_lgb_train, host_lgb_valid = add_fold_safe_encodings(
                host_x_train,
                host_y_train,
                host_x_valid,
                host_groups,
                alpha=DEFAULT_HOST_EXPERT_TARGET_ENCODING_ALPHA,
                include_pairs=True,
                add_target=True,
                add_frequency=False,
                inner_splits=DEFAULT_TARGET_ENCODING_INNER_FOLDS,
                random_state=RANDOM_SEED,
            )
            host_lgb_train, host_lgb_valid = to_lightgbm_categories(
                host_lgb_train, host_lgb_valid, categorical
            )
            host_model = build_lightgbm(
                DEFAULT_HOST_EXPERT_ITERATIONS,
                DEFAULT_HOST_EXPERT_SEED,
                num_leaves=15,
                min_child_samples=25,
                learning_rate=0.025,
                reg_lambda=5.0,
                reg_alpha=0.2,
                max_bin=127,
            )
            host_model.fit(
                host_lgb_train,
                host_y_train,
                categorical_feature=categorical,
            )
            host_pred[host_valid_rows] = np.clip(
                host_model.predict(host_lgb_valid), 0.0, cap_log
            )
            print(
                f"Hosting specialist {host_value}: {len(host_train_rows)} train / "
                f"{len(host_valid_rows)} valid",
                flush=True,
            )
            del host_model, host_x_train, host_x_valid, host_y_train
            del host_groups, host_lgb_train, host_lgb_valid
            gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        valid_idx=valid_idx.astype(np.int32),
        y_valid=y_valid.astype(np.float32),
        cat_pred=cat_pred.astype(np.float32),
        lgb_pred=lgb_pred.astype(np.float32),
        bucket_pred=bucket_pred.astype(np.float32),
        knn_pred=knn_pred.astype(np.float32),
        category_pred=category_pred.astype(np.float32),
        host_pred=host_pred.astype(np.float32),
        cat_importance=cat_importance,
        lgb_importance=np.mean(np.vstack(lgb_importances), axis=0),
        bucket_importance=bucket_importance,
        cat_feature_names=np.asarray(x_train.columns, dtype=str),
        lgb_feature_names=np.asarray(lgb_x_train.columns, dtype=str),
        bucket_feature_names=np.asarray(bucket_train.columns, dtype=str),
        repeat=np.asarray([args.repeat], dtype=np.int16),
        dropped_features=np.asarray(dropped_features, dtype=str),
        fold=np.asarray([args.fold], dtype=np.int16),
    )
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
