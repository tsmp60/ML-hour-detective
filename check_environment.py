"""Verify that all runtime dependencies for Hour Detective are importable."""
from __future__ import annotations

import importlib
import sys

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
    print("\nAll runtime dependencies are available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
