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
            (f"{a}__x__{}")
        )