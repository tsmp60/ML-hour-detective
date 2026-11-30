"""One model-family / one CV-fold worker for isolated candidate testing."""
from __future__ import annotations
import argparse, gc, os
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from config import MAX_TARGET_HOURS
from data_utils import load_training_data
from features import make_features, clean_tree_feature_schema

SEEDS = (42, 2027, 2028)

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", choices=["xgboost", "extra_trees", "hist", "ridge", "catboost7", "catboost8"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    frame, hours = load_training_data(Path(__file__).resolve().parent / "train.csv")
    y = np.log1p(hours)
    all_x, categories = make_features(frame)
    strata = pd.qcut(pd.Series(y).rank(method="first"), q=8, labels=False, duplicates="drop").to_numpy()
    groups = pd.util.hash_pandas_object(all_x, index=False).to_numpy(dtype="uint64")
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed).split(all_x, strata, groups=groups))
    if not 1 <= a.fold <= 5:
        raise ValueError("fold must be in 1..5")
    train_idx, valid_idx = splits[a.fold - 1]
    xtr = all_x.iloc[train_idx].copy(); xva = all_x.iloc[valid_idx].copy()
    yt, yv = y[train_idx], y[valid_idx]
    xtr, xva, categories, dropped = clean_tree_feature_schema(xtr, xva, categories)
    numeric = [c for c in xtr.columns if c not in categories]
    print(f"fold={a.fold} model={a.model} rows={len(train_idx)}", flush=True)

    prediction = None
    if a.model in ("xgboost", "extra_trees"):
        prep = ColumnTransformer([
            ("num", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categories),
        ])
        tx = prep.fit_transform(xtr); vx = prep.transform(xva)
        preds=[]
        for seed in SEEDS:
            if a.model == "xgboost":
                model = XGBRegressor(
                    objective="reg:squarederror", n_estimators=650, max_depth=4,
                    learning_rate=0.03, min_child_weight=5, subsample=0.85,
                    colsample_bytree=0.85, reg_lambda=8.0, max_bin=128,
                    tree_method="hist", n_jobs=2, random_state=seed, verbosity=0,
                )
            else:
                model = ExtraTreesRegressor(
                    n_estimators=350, max_features=0.85, min_samples_leaf=4,
                    n_jobs=2, random_state=seed,
                )
            model.fit(tx, yt)
            preds.append(model.predict(vx))
            del model
        prediction = np.mean(np.vstack(preds), axis=0)

    elif a.model == "hist":
        prep = ColumnTransformer([
            ("num", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]), categories),
        ], sparse_threshold=0.0)
        tx = prep.fit_transform(xtr).astype(np.float32); vx = prep.transform(xva).astype(np.float32)
        preds=[]
        for seed in SEEDS:
            model = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
                min_samples_leaf=30, l2_regularization=5.0, random_state=seed,
            )
            model.fit(tx, yt); preds.append(model.predict(vx)); del model
        prediction = np.mean(np.vstack(preds), axis=0)

    elif a.model == "ridge":
        prep = ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categories),
        ])
        tx = prep.fit_transform(xtr); vx = prep.transform(xva)
        preds=[]
        for alpha in (10.0, 25.0, 50.0):
            model = Ridge(alpha=alpha); model.fit(tx, yt); preds.append(model.predict(vx))
        prediction = np.mean(np.vstack(preds), axis=0)

    else:
        depth = 7 if a.model == "catboost7" else 8
        iterations = 1400 if depth == 7 else 1500
        preds=[]
        for seed in (42,):
            model = CatBoostRegressor(
                iterations=iterations, depth=depth, learning_rate=0.02,
                loss_function="RMSE", eval_metric="RMSE", l2_leaf_reg=9.0,
                random_strength=0.7, random_seed=seed, thread_count=2,
                allow_writing_files=False, verbose=False,
            )
            model.fit(xtr, yt, cat_features=categories, verbose=False)
            preds.append(model.predict(xva)); del model; gc.collect()
        prediction = np.mean(np.vstack(preds), axis=0)

    prediction = np.clip(np.asarray(prediction, dtype=np.float32), 0.0, np.log1p(MAX_TARGET_HOURS))
    score = float(np.sqrt(np.mean(np.square(yv - prediction))))
    print(f"{a.model} fold {a.fold} RMSLE={score:.6f}", flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, valid_idx=valid_idx.astype(np.int32), y_valid=yv.astype(np.float32), prediction=prediction, dropped_features=np.asarray(dropped, dtype=str))
    print(f"saved {a.output}", flush=True)

if __name__ == "__main__":
    main()
