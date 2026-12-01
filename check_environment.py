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
        }
        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(
                    f"{key} in model_config.json does not match config.py; "
                    "keep validation and submission settings identical."
                )
        print("[OK] category specialist settings match between config.py and model_config.json")
    except Exception as exc:
        print(f"[CONFIG MISMATCH] {type(exc).__name__}: {exc}")
        return 1

    print("\nAll runtime dependencies and model settings are available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())