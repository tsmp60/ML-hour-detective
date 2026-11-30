"""Haggle entry point: train on supplied files and write predictions.csv."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

# Set thread limits before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd

from config import (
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
    DEFAULT_USE_TARGET_ENCODING,
    DEFAULT_TARGET_ENCODING_ALPHA,
    DEFAULT_TARGET_ENCODING_INNER_FOLDS,
    ID_COLUMN,
    MAX_PREDICTION_SECONDS,
    MAX_TARGET_HOURS,
    RANDOM_SEED,
    ROOT,
    TARGET_COLUMN,
    TARGET_DERIVED_COLUMNS,
)
from data_utils import load_training_data
from features import make_train_test_features, to_lightgbm_categories
from models import build_catboost, build_lightgbm, log_prediction_to_hours
from target_encoding import add_fold_safe_encodings, make_group_ids


def _load_settings() -> dict:
    path = ROOT / "model_config.json"
    defaults = {
        "catboost_iterations": DEFAULT_CATBOOST_ITERATIONS,
        "lightgbm_iterations": DEFAULT_LIGHTGBM_ITERATIONS,
        "catboost_weight": DEFAULT_CATBOOST_WEIGHT,
        "lightgbm_weight": DEFAULT_LIGHTGBM_WEIGHT,
        "lightgbm_seeds": list(DEFAULT_LIGHTGBM_SEEDS),
        "lightgbm_num_leaves": DEFAULT_LIGHTGBM_NUM_LEAVES,
        "lightgbm_min_child_samples": DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES,
        "lightgbm_learning_rate": DEFAULT_LIGHTGBM_LEARNING_RATE,
        "lightgbm_reg_lambda": DEFAULT_LIGHTGBM_REG_LAMBDA,
        "lightgbm_reg_alpha": DEFAULT_LIGHTGBM_REG_ALPHA,
        "lightgbm_max_bin": DEFAULT_LIGHTGBM_MAX_BIN,
        "catboost_seed": RANDOM_SEED,
        "target_cap_hours": MAX_TARGET_HOURS,
        "use_target_encoding": DEFAULT_USE_TARGET_ENCODING,
        "target_encoding_alpha": DEFAULT_TARGET_ENCODING_ALPHA,
        "target_encoding_inner_folds": DEFAULT_TARGET_ENCODING_INNER_FOLDS,
    }
    if not path.is_file():
        return defaults
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read model_config.json: {exc}") from exc
    if not isinstance(saved, dict):
        raise ValueError("model_config.json must contain a JSON object.")
    defaults.update(saved)

    positive_integer_keys = (
        "catboost_iterations", "lightgbm_iterations", "lightgbm_num_leaves",
        "lightgbm_min_child_samples", "lightgbm_max_bin",
    )
    for key in positive_integer_keys:
        value = defaults.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"model_config.json setting {key!r} must be a positive integer.")

    cat_seed = defaults.get("catboost_seed")
    if isinstance(cat_seed, bool) or not isinstance(cat_seed, int):
        raise ValueError("model_config.json catboost_seed must be an integer.")
    seed_values = defaults.get("lightgbm_seeds")
    if not isinstance(seed_values, list) or not seed_values or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_values
    ):
        raise ValueError("model_config.json must contain a non-empty list of integer LightGBM seeds.")

    for key in (
        "catboost_weight", "lightgbm_weight", "lightgbm_learning_rate",
        "lightgbm_reg_lambda", "lightgbm_reg_alpha",
    ):
        value = defaults.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"model_config.json setting {key!r} must be a finite number.")
    if defaults["lightgbm_learning_rate"] <= 0:
        raise ValueError("LightGBM learning rate must be positive.")
    if defaults["lightgbm_reg_lambda"] < 0 or defaults["lightgbm_reg_alpha"] < 0:
        raise ValueError("LightGBM regularization values cannot be negative.")

    use_target_encoding = defaults.get("use_target_encoding")
    if not isinstance(use_target_encoding, bool):
        raise ValueError("model_config.json use_target_encoding must be true or false.")
    alpha = defaults.get("target_encoding_alpha")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("model_config.json target_encoding_alpha must be a positive finite number.")
    inner_folds = defaults.get("target_encoding_inner_folds")
    if isinstance(inner_folds, bool) or not isinstance(inner_folds, int) or inner_folds < 2 or inner_folds > 10:
        raise ValueError("model_config.json target_encoding_inner_folds must be an integer from 2 to 10.")

    cap = defaults.get("target_cap_hours")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not np.isfinite(cap) or cap <= 0:
        raise ValueError("model_config.json target_cap_hours must be a positive finite number.")
    defaults["target_cap_hours"] = min(MAX_TARGET_HOURS, float(cap))
    return defaults


def _time_guard(started: float, stage: str) -> bool:
    """Return False rather than starting another fit near the hard time limit."""
    elapsed = time.monotonic() - started
    if elapsed >= MAX_PREDICTION_SECONDS:
        print(
            f"Warning: runtime budget reached before {stage}; using completed models.",
            file=sys.stderr,
        )
        return False
    return True


def main() -> None:
    started = time.monotonic()
    train_path = ROOT / "train.csv"
    test_path = ROOT / "test.csv"
    output_path = ROOT / "predictions.csv"
    if output_path.exists():
        output_path.unlink()
    if not test_path.is_file():
        raise FileNotFoundError("Haggle must provide test.csv beside predict.py.")

    train_frame, target_hours = load_training_data(train_path)
    test_frame = pd.read_csv(test_path, dtype={ID_COLUMN: "string"})
    if ID_COLUMN not in test_frame.columns:
        raise ValueError(f"test.csv is missing the required {ID_COLUMN!r} column.")
    if test_frame.empty:
        raise ValueError("test.csv contains no projects.")
    if test_frame[ID_COLUMN].isna().any() or test_frame[ID_COLUMN].astype(str).str.strip().eq("").any():
        raise ValueError("test.csv contains a missing or blank project_id.")
    if test_frame[ID_COLUMN].astype(str).duplicated().any():
        raise ValueError("test.csv contains duplicate project IDs.")

    # The shared config is the sole source of truth for label-only columns.
    expected_test_columns = set(train_frame.columns) - set(TARGET_DERIVED_COLUMNS)
    actual_test_columns = set(test_frame.columns)
    missing_columns = sorted(expected_test_columns - actual_test_columns)
    unexpected_columns = sorted(actual_test_columns - expected_test_columns)
    if missing_columns or unexpected_columns:
        raise ValueError(
            "test.csv schema does not match train.csv. "
            f"Missing: {missing_columns[:8]}; unexpected: {unexpected_columns[:8]}"
        )

    x_train, x_test, categorical_columns = make_train_test_features(train_frame, test_frame)
    forbidden_inputs = set(TARGET_DERIVED_COLUMNS) | {ID_COLUMN}
    leaked = sorted(set(x_train.columns) & forbidden_inputs)
    if leaked:
        raise RuntimeError(f"Label-derived or identifier columns entered model features: {leaked}")
    if list(x_train.columns) != list(x_test.columns):
        raise RuntimeError("Train/test feature schemas do not match.")

    target_log = np.log1p(target_hours)
    settings = _load_settings()
    cat_weight = float(settings["catboost_weight"])
    lgb_weight = float(settings["lightgbm_weight"])
    if cat_weight < 0 or lgb_weight < 0 or not np.isclose(cat_weight + lgb_weight, 1.0, atol=1e-6):
        raise ValueError("Blend weights in model_config.json must sum to 1.")
    target_cap = min(MAX_TARGET_HOURS, max(0.1, float(settings["target_cap_hours"])))
    cap_log = float(np.log1p(target_cap))

    cat_prediction: np.ndarray | None = None
    lgb_seed_predictions: list[np.ndarray] = []

    # A CatBoost import/fit/predict failure does not prevent LightGBM fallback.
    if _time_guard(started, "CatBoost"):
        try:
            cat_model = build_catboost(
                int(settings["catboost_iterations"]), int(settings.get("catboost_seed", RANDOM_SEED))
            )
            cat_model.fit(x_train, target_log, cat_features=categorical_columns, verbose=False)
            cat_prediction = np.clip(cat_model.predict(x_test), 0.0, cap_log)
            del cat_model
            gc.collect()
            print("CatBoost member: PASS", flush=True)
        except Exception as exc:
            print(f"Warning: CatBoost member failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            cat_prediction = None

    # LightGBM receives additional smoothed target means. Training-row values
    # are inner-fold OOF values with exact duplicate groups excluded; test-row
    # values are mapped from the complete supplied training partition.
    # CatBoost deliberately keeps its original categorical feature matrix.
    lgb_features_train = x_train
    lgb_features_test = x_test
    if settings.get("use_target_encoding", DEFAULT_USE_TARGET_ENCODING) and _time_guard(
        started, "fold-safe target encoding"
    ):
        try:
            groups = make_group_ids(x_train)
            lgb_features_train, lgb_features_test = add_fold_safe_encodings(
                x_train,
                target_log,
                x_test,
                groups,
                alpha=float(settings.get("target_encoding_alpha", DEFAULT_TARGET_ENCODING_ALPHA)),
                include_pairs=True,
                add_target=True,
                add_frequency=False,
                inner_splits=int(settings.get("target_encoding_inner_folds", DEFAULT_TARGET_ENCODING_INNER_FOLDS)),
                random_state=RANDOM_SEED,
            )
            if list(lgb_features_train.columns) != list(lgb_features_test.columns):
                raise RuntimeError("Target-encoded LightGBM train/test schemas do not match.")
            print(
                f"LightGBM target encoding: PASS (+{lgb_features_train.shape[1] - x_train.shape[1]} features)",
                flush=True,
            )
        except Exception as exc:
            # A target-encoding failure falls back to the proven base features.
            lgb_features_train = x_train
            lgb_features_test = x_test
            print(
                f"Warning: target encoding failed; using original LightGBM features: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    # Each LightGBM seed is isolated so one failed fit can be skipped.
    try:
        lgb_train, lgb_test = to_lightgbm_categories(
            lgb_features_train, lgb_features_test, categorical_columns
        )
    except Exception as exc:
        lgb_train = lgb_test = None
        print(f"Warning: LightGBM preprocessing failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    if lgb_train is not None and lgb_test is not None:
        for seed in settings["lightgbm_seeds"]:
            stage = f"LightGBM seed {seed}"
            if not _time_guard(started, stage):
                break
            try:
                model = build_lightgbm(
                    int(settings["lightgbm_iterations"]), int(seed),
                    num_leaves=int(settings.get("lightgbm_num_leaves", DEFAULT_LIGHTGBM_NUM_LEAVES)),
                    min_child_samples=int(settings.get("lightgbm_min_child_samples", DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES)),
                    learning_rate=float(settings.get("lightgbm_learning_rate", DEFAULT_LIGHTGBM_LEARNING_RATE)),
                    reg_lambda=float(settings.get("lightgbm_reg_lambda", DEFAULT_LIGHTGBM_REG_LAMBDA)),
                    reg_alpha=float(settings.get("lightgbm_reg_alpha", DEFAULT_LIGHTGBM_REG_ALPHA)),
                    max_bin=int(settings.get("lightgbm_max_bin", DEFAULT_LIGHTGBM_MAX_BIN)),
                )
                model.fit(lgb_train, target_log, categorical_feature=categorical_columns)
                lgb_seed_predictions.append(np.clip(model.predict(lgb_test), 0.0, cap_log))
                del model
                print(f"LightGBM seed {seed}: PASS", flush=True)
            except Exception as exc:
                print(f"Warning: LightGBM seed {seed} failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    lgb_prediction = np.mean(np.vstack(lgb_seed_predictions), axis=0) if lgb_seed_predictions else None
    available_weight = (cat_weight if cat_prediction is not None else 0.0) + (lgb_weight if lgb_prediction is not None else 0.0)
    if available_weight > 0:
        blended_log = np.zeros(len(test_frame), dtype=float)
        if cat_prediction is not None:
            blended_log += (cat_weight / available_weight) * cat_prediction
        if lgb_prediction is not None:
            blended_log += (lgb_weight / available_weight) * lgb_prediction
    else:
        # Last-resort deterministic fallback, still valid under the metric.
        print("Warning: no boosting model was available; using training median.", file=sys.stderr)
        blended_log = np.full(len(test_frame), float(np.median(target_log)), dtype=float)

    predictions = np.clip(log_prediction_to_hours(blended_log), 0.0, target_cap)
    if len(predictions) != len(test_frame):
        raise RuntimeError("The model did not create one prediction per test row.")
    if not np.isfinite(predictions).all() or (predictions < 0).any():
        raise RuntimeError("The model produced invalid predictions.")
    if time.monotonic() - started > MAX_PREDICTION_SECONDS:
        raise TimeoutError("Prediction exceeded the configured safety runtime budget.")

    output = pd.DataFrame(
        {ID_COLUMN: test_frame[ID_COLUMN].astype(str).to_numpy(), TARGET_COLUMN: predictions.astype(float)}
    )
    temporary_output = output_path.with_suffix(".tmp")
    output.to_csv(temporary_output, index=False)
    temporary_output.replace(output_path)
    print("ML prediction run: COMPLETE", flush=True)
    print(f"Predictions written: {output_path.name} ({len(output):,} rows)", flush=True)
    print(f"Runtime: {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ML prediction failed: {exc}", file=sys.stderr)
        raise
