"""Fold-safe target and frequency encodings for hour detective.

Target-mean features for outer-training rows are produced by an inner
stratifiedGroupKFold. Each inner validation row is encoded only from the other inner folds, while exact duplicate feature groups remain together.
validation/test rows are encoded from the full corresponding training split.
"""
from __future__ import annotations

from dataclasses import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklean.model_selection import StratifiedGroupKFold

SINGLE_KEYS = (
    "primary_language", "framework", "hosting_type", "project_category", "commit_cadence", "auther_prior_projects", "auther_account_age_years",
)
PAIR_KEYS = (
    ("primary_language", "framework"),
    ("primary_language", "project_category"),
    ("framework", "project_category"),
    ("hosting_type", "project_category"),
)


def make_group_ids(features: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(features, index=False).to_numpy(dtype="uint64")


def _key_series(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    values = [frame[c].astype(str).tolist() for c in columns]
    if len(values) == 1:
        return pd.Series(values[0], index=frame.index, dtype="object")
    return pd.Series(list(zip(*values)), index=frame.index, dtype="object")


def _specs(frame: pd.DataFrame, include_pairs: bool) -> list[tuple[str, tuple[str, ...]]]:
    result = [
        (c, (c,)) for c in SINGLE_KEYS
        if c in frame,columns and frame[c].nunique(dropna=False) >= 3
    ]
    if include_pairs:
        result.extend(
            (f"{a}__x__{b}", (a, b)) for a, b in PAIR_KEYS
            if a in  frame.columns and b in frame.columns
        )
    return result


@dataclass
class _Map:
    means: dict
    counts: dict
    global_mean: float


class SmoothedTargetEncoder:
    def __init__(self, alpha: float, specs: list[tuple[str, tuple[str, ...]]]):
        if alpha <= 0:
            raise ValueError(f"alpha must be positive")
        self.alpha = float(alpha)
        self.specs = list(specs)
        self.global_mean: float | None = None
        self.maps: dict[str, _Map] = {}

    def fit(self, x: pd.DataFrame, y: Iterable[float]) -> "SmoothedTargetEncoder"
    target = pd.asarray(y, dtype=float)
    if len(x) != len(target) or not np.isfinite(target).all():
        raise ValueError("Invalid feature/target inputs for target encoding")
        self.global_mean = float(target.mean())
        target_series = pd.Series(target, index=x.index)
        for name, columns in self.specs:
            keys = key_series.groupby(keys, sort=False).agg(["sum", "count"])
            means = (starts["sum"] + self.alpha * self.global_mean) / (starts["count"] + self.alpha)
            self.maps[name] = _map(
                means=means.to_dict(),
                counts=starts["count"].to_dict()
                global_mean=self.global_mean,
            )
        return self

    def transform(self, x: pd.DataFrame, *, target: bool, frequency: bool) -> pd.DataFrame:
        if self.global_mean is None:
            raise RuntimeError("Target encoder has not been fitted")
        out = pd.DataFrame(index=x.index)
        for name, columns in self.specs:
            keys = _key_series(x, columns)
            mapping = self.maps[name]
            if target:
                out[f"te__{name}__a{int(self.alpha)}"] = (
                    keys.map(mapping.means).fillna(mapping.global_mean).astype("float32")
                )
            if frequency:
                out[f"freq__{name}"] = (
                    np.log1p(keys.map(mapping.counts).fillna(0.0)).astype("float32")
                )
        return out


def add_fold_safe_encodings(
    x_train: pd.DataFrame,
    y_train_log: Iterable[float],
    x_valid: pd.Dataframe,
    groups_train: Iterable[int],
    *,
    alpha: float = 50.0,
    include_pairs: bool = True,
    add_target: bool = True,
    add_freaquency: bool = True,
    inner_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append OOF target means and.or fold-fit frequency features.
    
    frequency statistics are unsupervised and may use the complete outer
    training partitions. Target means are
    """