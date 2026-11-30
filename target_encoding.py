"""Fold-safe target and frequency encodings for Hour Detective.

Target-mean features for outer-training rows are produced by an inner
StratifiedGroupKFold. Each inner validation row is encoded only from the other
inner folds, while exact duplicate feature groups remain together. Outer
validation/test rows are encoded from the full corresponding training split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SINGLE_KEYS = (
    "primary_language", "framework", "hosting_type", "project_category",
    "commit_cadence", "author_prior_projects", "author_account_age_years",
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
        if c in frame.columns and frame[c].nunique(dropna=False) >= 3
    ]
    if include_pairs:
        result.extend(
            (f"{a}__x__{b}", (a, b)) for a, b in PAIR_KEYS
            if a in frame.columns and b in frame.columns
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
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.specs = list(specs)
        self.global_mean: float | None = None
        self.maps: dict[str, _Map] = {}

    def fit(self, x: pd.DataFrame, y: Iterable[float]) -> "SmoothedTargetEncoder":
        target = np.asarray(y, dtype=float)
        if len(x) != len(target) or not np.isfinite(target).all():
            raise ValueError("Invalid feature/target inputs for target encoding")
        self.global_mean = float(target.mean())
        target_series = pd.Series(target, index=x.index)
        for name, columns in self.specs:
            keys = _key_series(x, columns)
            stats = target_series.groupby(keys, sort=False).agg(["sum", "count"])
            means = (stats["sum"] + self.alpha * self.global_mean) / (stats["count"] + self.alpha)
            self.maps[name] = _Map(
                means=means.to_dict(),
                counts=stats["count"].to_dict(),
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
    x_valid: pd.DataFrame,
    groups_train: Iterable[int],
    *,
    alpha: float = 50.0,
    include_pairs: bool = True,
    add_target: bool = True,
    add_frequency: bool = True,
    inner_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append OOF target means and/or fold-fit frequency features.

    Frequency statistics are unsupervised and may use the complete outer
    training partition. Target means are stricter: every outer-training row is
    encoded from an inner training partition that excludes its entire group.
    """
    y = np.asarray(y_train_log, dtype=float)
    groups = np.asarray(groups_train, dtype="uint64")
    if len(x_train) != len(y) or len(y) != len(groups):
        raise ValueError("Feature, target and group lengths do not match")
    specs = _specs(x_train, include_pairs)
    train_extra = pd.DataFrame(index=x_train.index)
    valid_extra = pd.DataFrame(index=x_valid.index)

    # Frequency encoding: derived only from outer-training category counts.
    if add_frequency:
        frequency_encoder = SmoothedTargetEncoder(alpha=alpha, specs=specs).fit(x_train, y)
        train_extra = pd.concat(
            [train_extra, frequency_encoder.transform(x_train, target=False, frequency=True)], axis=1
        )
        valid_extra = pd.concat(
            [valid_extra, frequency_encoder.transform(x_valid, target=False, frequency=True)], axis=1
        )

    # Target encoding: nested, group-aware OOF values for training rows.
    if add_target:
        strata = pd.qcut(
            pd.Series(y).rank(method="first"), q=8,
            labels=False, duplicates="drop",
        ).to_numpy()
        unique_groups = np.unique(groups)
        n_inner = min(int(inner_splits), len(unique_groups))
        if n_inner < 2:
            raise ValueError("Not enough duplicate groups for inner target encoding")
        splitter = StratifiedGroupKFold(
            n_splits=n_inner, shuffle=True, random_state=int(random_state)
        )
        oof_extra = pd.DataFrame(index=x_train.index)
        for name, _ in specs:
            oof_extra[f"te__{name}__a{int(alpha)}"] = np.nan

        for inner_train_idx, inner_valid_idx in splitter.split(x_train, strata, groups=groups):
            encoder = SmoothedTargetEncoder(alpha=alpha, specs=specs).fit(
                x_train.iloc[inner_train_idx], y[inner_train_idx]
            )
            encoded = encoder.transform(
                x_train.iloc[inner_valid_idx], target=True, frequency=False
            )
            oof_extra.loc[encoded.index, encoded.columns] = encoded

        if oof_extra.isna().any().any():
            raise RuntimeError("Inner OOF target encoding left missing values")

        full_encoder = SmoothedTargetEncoder(alpha=alpha, specs=specs).fit(x_train, y)
        valid_te = full_encoder.transform(x_valid, target=True, frequency=False)
        train_extra = pd.concat([train_extra, oof_extra.astype("float32")], axis=1)
        valid_extra = pd.concat([valid_extra, valid_te.astype("float32")], axis=1)

    return (
        pd.concat([x_train, train_extra], axis=1),
        pd.concat([x_valid, valid_extra], axis=1),
    )
