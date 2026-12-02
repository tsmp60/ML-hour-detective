"""Run an isolated, group-aware holdout through the exact Haggle predictor.

This test does not run the expensive cross-validation training script first.
It copies the selected model_config.json, creates a temporary train/test split,
then exercises predict.py exactly as Haggle does.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import ID_COLUMN, MAX_TARGET_HOURS, ROOT, TARGET_COLUMN, TARGET_DERIVED_COLUMNS
from data_utils import load_training_data
from features import make_features, make_train_test_features


SCRIPT_FILES = (
    "config.py",
    "data_utils.py",
    "features.py",
    "models.py",
    "knn_model.py",
    "target_encoding.py",
    "predict.py",
    "model_config.json",
)


def _run_predict(command: list[str], cwd: Path, env: dict[str, str]) -> tuple[str, float]:
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Haggle-style prediction exceeded the 10-minute limit.") from exc
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        raise RuntimeError(
            "Haggle-style prediction failed.\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    return result.stdout, elapsed


def main() -> None:
    source_train = ROOT / "train.csv"
    model_config = ROOT / "model_config.json"
    if not model_config.is_file():
        raise FileNotFoundError("model_config.json is missing. Restore the supplied model config.")

    print("Loading training data and building validation split...", flush=True)
    frame, target = load_training_data(source_train)
    features, _ = make_features(frame)
    groups = pd.util.hash_pandas_object(features, index=False).to_numpy(dtype="uint64")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=2026)
    train_idx, test_idx = next(splitter.split(features, target, groups=groups))

    print(f"Prepared grouped holdout: {len(train_idx):,} train / {len(test_idx):,} validation rows.", flush=True)
    training_part = frame.iloc[train_idx].copy()
    # Derive the test schema from the same shared label-column definition as
    # predict.py. This prevents the validation harness from drifting from the
    # runner contract when a label-only column is added later.
    test_part = frame.iloc[test_idx].drop(
        columns=[column for column in TARGET_DERIVED_COLUMNS if column in frame.columns],
        errors="ignore",
    )
    expected_test_columns = set(training_part.columns) - set(TARGET_DERIVED_COLUMNS)
    if set(test_part.columns) != expected_test_columns:
        raise RuntimeError("The synthetic test.csv schema does not match the Haggle contract.")

    # Check schema alignment under two common edge cases: a category unseen
    # during training and a numeric feature that is entirely missing in test.
    edge_test = test_part.head(2).copy()
    if "author_prior_projects" in edge_test.columns:
        edge_test.loc[:, "author_prior_projects"] = "__UNSEEN_TEST_CATEGORY__"
    if "page_weight_kb" in edge_test.columns:
        edge_test.loc[:, "page_weight_kb"] = np.nan
    print("Checking train/test feature schema...", flush=True)
    edge_train_x, edge_test_x, edge_categories = make_train_test_features(
        training_part, edge_test
    )
    forbidden_model_inputs = set(TARGET_DERIVED_COLUMNS) | {ID_COLUMN}
    leaked_features = sorted(set(edge_train_x.columns) & forbidden_model_inputs)
    if leaked_features:
        raise RuntimeError(f"Label-derived or ID columns entered model features: {leaked_features}")
    if list(edge_train_x.columns) != list(edge_test_x.columns):
        raise RuntimeError("Train/test feature columns do not align for edge-case input.")
    # The raw test schema is checked above; engineered features are derived
    # from those raw columns and therefore need not appear as raw CSV columns.
    full_train_x, full_test_x, _ = make_train_test_features(training_part, test_part)
    print("Feature schema checks passed; preparing isolated predictor run...", flush=True)
    if list(full_train_x.columns) != list(full_test_x.columns):
        raise RuntimeError("A model feature cannot be constructed from synthetic test.csv.")
    if "author_prior_projects" in edge_categories and not edge_test_x[
        "author_prior_projects"
    ].eq("__UNSEEN_TEST_CATEGORY__").all():
        raise RuntimeError("Unseen categorical values were not preserved safely.")

    with tempfile.TemporaryDirectory(prefix="ml_haggle_check_") as temp:
        temp_dir = Path(temp)
        for filename in SCRIPT_FILES:
            shutil.copy2(ROOT / filename, temp_dir / filename)
        training_part.to_csv(temp_dir / "train.csv", index=False)
        test_part.to_csv(temp_dir / "test.csv", index=False)
        # Confirm predict.py clears a stale output before starting a fresh run.
        (temp_dir / "predictions.csv").write_text("stale output\n", encoding="utf-8")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["NUMEXPR_NUM_THREADS"] = "2"

        print("Running predict.py in an isolated directory...", flush=True)
        stdout, elapsed = _run_predict(
            [sys.executable, str(temp_dir / "predict.py")], temp_dir, env
        )

        # A valid predictions.csv is not enough: predict.py has graceful
        # fallbacks, so a broken optional component can otherwise go unnoticed.
        # Require every configured ensemble member to report that it actually
        # fitted and predicted on this test split.
        settings = json.loads(model_config.read_text(encoding="utf-8"))
        required_messages: list[str] = []
        if float(settings.get("catboost_weight", 0.0)) > 0:
            required_messages.append("CatBoost member: PASS")
        if float(settings.get("lightgbm_weight", 0.0)) > 0:
            missing_seeds = [
                int(seed) for seed in settings.get("lightgbm_seeds", [])
                if f"LightGBM seed {int(seed)}: PASS" not in stdout
            ]
            if missing_seeds:
                raise RuntimeError(
                    "Configured LightGBM seeds did not all run successfully: "
                    f"{missing_seeds}. Predictor output:\n{stdout}"
                )
        if settings.get("use_target_encoding", False):
            required_messages.append("LightGBM target encoding: PASS")
        if settings.get("use_bucket_mixture", False) and float(
            settings.get("bucket_mixture_weight", 0.0)
        ) > 0:
            required_messages.append("Three-expert mixture: PASS")
        if settings.get("use_knn_blend", False) and float(
            settings.get("knn_blend_weight", 0.0)
        ) > 0:
            required_messages.append("Nearest-neighbour member: PASS")

        missing_messages = [message for message in required_messages if message not in stdout]
        if missing_messages:
            raise RuntimeError(
                "The prediction file was written, but configured model components "
                "were silently skipped or fell back: "
                f"{missing_messages}. Predictor output:\n{stdout}"
            )

        # Validate category specialists when at least one configured category
        # is actually eligible in this split. Otherwise their absence is valid.
        if settings.get("use_category_experts", False):
            category_col = "project_category"
            configured = settings.get("category_expert_categories", [])
            min_rows = int(settings.get("category_expert_min_train_rows", 100))
            weights = settings.get("category_expert_blend_weights", {})
            if category_col in training_part.columns and category_col in test_part.columns:
                train_categories = training_part[category_col].fillna("__MISSING__").astype(str)
                test_categories = test_part[category_col].fillna("__MISSING__").astype(str)
                eligible = [
                    category for category in configured
                    if float(weights.get(category, settings.get("category_expert_blend_weight", 0.0))) > 0
                    and int((train_categories == category).sum()) >= min_rows
                    and bool((test_categories == category).any())
                ]
                if eligible and "Category-specialist blend: PASS" not in stdout:
                    raise RuntimeError(
                        "Eligible category specialists did not run. "
                        f"Expected at least one of {eligible}. Predictor output:\n{stdout}"
                    )

        # Check the hosting-specialist stage when at least one configured
        # hosting family is represented in both the supplied training and test rows.
        if settings.get("use_host_experts", False) and float(
            settings.get("host_expert_blend_weight", 0.0)
        ) > 0:
            host_col = "hosting_type"
            configured_hosts = settings.get("host_expert_categories", [])
            min_host_rows = int(settings.get("host_expert_min_train_rows", 150))
            if host_col in training_part.columns and host_col in test_part.columns:
                train_hosts = training_part[host_col].fillna("__MISSING__").astype(str)
                test_hosts = test_part[host_col].fillna("__MISSING__").astype(str)
                eligible_hosts = [
                    host for host in configured_hosts
                    if int((train_hosts == host).sum()) >= min_host_rows
                    and bool((test_hosts == host).any())
                ]
                if eligible_hosts:
                    missing_hosts = [
                        host for host in eligible_hosts
                        if f"Hosting specialist {host}: PASS" not in stdout
                    ]
                    if missing_hosts or "Host-specialist blend: PASS" not in stdout:
                        raise RuntimeError(
                            "Eligible hosting specialists did not all run. "
                            f"Missing: {missing_hosts}. Predictor output:\n{stdout}"
                        )

        output_path = temp_dir / "predictions.csv"
        if not output_path.is_file():
            raise RuntimeError("predict.py finished but did not create predictions.csv.")
        output = pd.read_csv(output_path, dtype={ID_COLUMN: "string"})

        expected_columns = [ID_COLUMN, TARGET_COLUMN]
        if list(output.columns) != expected_columns:
            raise RuntimeError(f"Wrong output columns: {list(output.columns)}")
        if len(output) != len(test_part):
            raise RuntimeError("Prediction row count does not match the held-out test set.")
        if output[ID_COLUMN].astype(str).tolist() != test_part[ID_COLUMN].astype(str).tolist():
            raise RuntimeError("Prediction IDs are missing, reordered, or incorrect.")
        if output[ID_COLUMN].astype(str).duplicated().any():
            raise RuntimeError("Output contains duplicate project IDs.")

        predicted = pd.to_numeric(output[TARGET_COLUMN], errors="coerce").to_numpy()
        if (
            not np.isfinite(predicted).all()
            or (predicted < 0).any()
            or (predicted > MAX_TARGET_HOURS).any()
        ):
            raise RuntimeError("Predictions contain invalid or out-of-range values.")
        actual = target[test_idx]
        score = float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2)))

    print()
    print("╭──────────────────────────────────────────────╮")
    print("│             ML · LOCAL SHIP CHECK             │")
    print("╰──────────────────────────────────────────────╯")
    print("  Group-aware holdout split      PASS")
    print("  Haggle predictor execution     PASS")
    print("  Prediction file format         PASS")
    print("  Project IDs and row order      PASS")
    print("  Prediction value range         PASS")
    print("  Train/test edge-case schema    PASS")
    print("  No label/ID feature leakage    PASS")
    print("  Stale output protection        PASS")
    print()
    print(f"  Predictor runtime               {elapsed:,.2f} seconds")
    print(f"  Local holdout RMSLE             {score:.6f}")
    print("  Holdout score is diagnostic only, not a Haggle score.")
    print("  Runtime may differ on Haggle's hardware.")
    print()


if __name__ == "__main__":
    main()