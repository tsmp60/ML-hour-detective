"""Verify that all runtime dependencies for Hour Detective are importable."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from config import (
    DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS,
    DEFAULT_CATEGORY_EXPERT_CATEGORIES,
    DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS,
    DEFAULT_USE_HOST_EXPERTS,
    DEFAULT_HOST_EXPERT_BLEND_WEIGHT,
    DEFAULT_HOST_EXPERT_ITERATIONS,
    DEFAULT_HOST_EXPERT_SEED,
    DEFAULT_HOST_EXPERT_TARGET_ENCODING_ALPHA,
    DEFAULT_HOST_EXPERT_MIN_TRAIN_ROWS,
    DEFAULT_HOST_EXPERT_CATEGORIES,
)

REQUIRED_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
}


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    failed = []
    for package, module_name in REQUIRED_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"[OK] {package}: {version}")
        except Exception as exc:  # pragma: no cover - environment-specific
            failed.append((package, exc))
            print(f"[MISSING] {package}: {type(exc).__name__}: {exc}")
    if failed:
        print("\nInstall missing packages with: python -m pip install -r requirements.txt")
        return 1

    config_path = Path(__file__).resolve().parent / "model_config.json"
    try:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        expected = {
            "category_expert_blend_weights": DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS,
            "category_expert_categories": list(DEFAULT_CATEGORY_EXPERT_CATEGORIES),
            "category_expert_target_encoding_alphas": DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS,
            "use_host_experts": DEFAULT_USE_HOST_EXPERTS,
            "host_expert_blend_weight": DEFAULT_HOST_EXPERT_BLEND_WEIGHT,
            "host_expert_iterations": DEFAULT_HOST_EXPERT_ITERATIONS,
            "host_expert_seed": DEFAULT_HOST_EXPERT_SEED,
            "host_expert_target_encoding_alpha": DEFAULT_HOST_EXPERT_TARGET_ENCODING_ALPHA,
            "host_expert_min_train_rows": DEFAULT_HOST_EXPERT_MIN_TRAIN_ROWS,
            "host_expert_categories": list(DEFAULT_HOST_EXPERT_CATEGORIES),
        }
        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(
                    f"{key} in model_config.json does not match config.py; "
                    "keep validation and submission settings identical."
                )
        print("[OK] specialist settings match between config.py and model_config.json")
    except Exception as exc:
        print(f"[CONFIG MISMATCH] {type(exc).__name__}: {exc}")
        return 1

    print("\nAll runtime dependencies and model settings are available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())