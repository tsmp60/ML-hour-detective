"""Lazy CPU model factories and RMSLE helpers.

Optional boosting libraries are imported only when their model factory is
called, so a failure in one library does not prevent the other model family
from running.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from config import (
    DEFAULT_BUCKET_CLASSIFIER_ITERATIONS,
    DEFAULT_LIGHTGBM_LEARNING_RATE,
    DEFAULT_LIGHTGBM_MAX_BIN,
    DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES,
    DEFAULT_LIGHTGBM_NUM_LEAVES,
    DEFAULT_LIGHTGBM_REG_ALPHA,
    DEFAULT_LIGHTGBM_REG_LAMBDA,
    MAX_TARGET_HOURS,
    MAX_THREADS,
)


def build_catboost(iterations: int, seed: int):
    """Create the selected CatBoost regressor; import CatBoost on demand."""
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=max(100, int(iterations)),
        depth=6,
        learning_rate=0.025,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=10.0,
        random_strength=0.7,
        random_seed=int(seed),
        thread_count=max(1, int(MAX_THREADS)),
        allow_writing_files=False,
        verbose=False,
    )


def build_lightgbm(
    iterations: int,
    seed: int,
    *,
    num_leaves: int = DEFAULT_LIGHTGBM_NUM_LEAVES,
    min_child_samples: int = DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES,
    learning_rate: float = DEFAULT_LIGHTGBM_LEARNING_RATE,
    reg_lambda: float = DEFAULT_LIGHTGBM_REG_LAMBDA,
    reg_alpha: float = DEFAULT_LIGHTGBM_REG_ALPHA,
    max_bin: int = DEFAULT_LIGHTGBM_MAX_BIN,
):
    """Create the deterministic, regularized LightGBM CPU regressor."""
    from lightgbm import LGBMRegressor

    seed = int(seed)
    return LGBMRegressor(
        objective="regression",
        n_estimators=max(100, int(iterations)),
        learning_rate=float(learning_rate),
        num_leaves=max(3, int(num_leaves)),
        max_depth=-1,
        min_child_samples=max(5, int(min_child_samples)),
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=float(reg_lambda),
        reg_alpha=float(reg_alpha),
        max_bin=max(31, int(max_bin)),
        random_state=seed,
        bagging_seed=seed,
        feature_fraction_seed=seed,
        data_random_seed=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=max(1, int(MAX_THREADS)),
        verbosity=-1,
    )


def build_bucket_classifier(
    iterations: int = DEFAULT_BUCKET_CLASSIFIER_ITERATIONS,
    seed: int = 42,
):
    """Create the LightGBM classifier that routes rows to hour-range experts."""
    from lightgbm import LGBMClassifier

    seed = int(seed)
    return LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=max(100, int(iterations)),
        learning_rate=0.03,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=25,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=5.0,
        reg_alpha=0.2,
        max_bin=127,
        random_state=seed,
        bagging_seed=seed,
        feature_fraction_seed=seed,
        data_random_seed=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=max(1, int(MAX_THREADS)),
        verbosity=-1,
    )


def build_bucket_expert(
    iterations: int,
    seed: int = 42,
    min_child_samples: int = 25,
):
    """Create a regularized LightGBM regressor for one target-hour bucket."""
    from lightgbm import LGBMRegressor

    seed = int(seed)
    return LGBMRegressor(
        objective="regression",
        n_estimators=max(100, int(iterations)),
        learning_rate=0.025,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=max(5, int(min_child_samples)),
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=5.0,
        reg_alpha=0.2,
        max_bin=127,
        random_state=seed,
        bagging_seed=seed,
        feature_fraction_seed=seed,
        data_random_seed=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=max(1, int(MAX_THREADS)),
        verbosity=-1,
    )


def rmsle_from_log(actual_log: Iterable[float], predicted_log: Iterable[float]) -> float:
    """Compute RMSLE when inputs are already in log1p-hours space."""
    actual = np.asarray(actual_log, dtype=float)
    predicted = np.asarray(predicted_log, dtype=float)
    predicted = np.clip(predicted, 0.0, np.log1p(MAX_TARGET_HOURS))
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def log_prediction_to_hours(predicted_log: Iterable[float]) -> np.ndarray:
    """Convert log1p predictions to valid, capped hour values."""
    predicted = np.asarray(predicted_log, dtype=float)
    predicted = np.clip(predicted, 0.0, np.log1p(MAX_TARGET_HOURS))
    hours = np.expm1(predicted)
    return np.clip(hours, 0.0, MAX_TARGET_HOURS)
