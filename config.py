"""Shared settings for the Haggle Hour Detective model."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent

ID_COLUMN = "project_id"
TARGET_COLUMN = "hours_spent"
TARGET_DERIVED_COLUMNS = {TARGET_COLUMN, "log_hours", "hours_bucket"}

# The official Hour Detective data dictionary documents this target cap.
MAX_TARGET_HOURS = 140.7

RANDOM_SEED = 42
CV_FOLDS = 5
MAX_THREADS = 2
MAX_PREDICTION_SECONDS = 540  # Leave a 60-second safety margin under Haggle's limit.

# Chosen from grouped validation on the supplied 4,500-row training set.
DEFAULT_CATBOOST_ITERATIONS = 1177
DEFAULT_LIGHTGBM_ITERATIONS = 500
DEFAULT_LIGHTGBM_SEEDS = (42, 2027, 2028)
DEFAULT_CATBOOST_WEIGHT = 0.25
DEFAULT_LIGHTGBM_WEIGHT = 0.75

# LightGBM settings selected from paired fold comparisons.
DEFAULT_LIGHTGBM_NUM_LEAVES = 31
DEFAULT_LIGHTGBM_MIN_CHILD_SAMPLES = 35
DEFAULT_LIGHTGBM_LEARNING_RATE = 0.02
DEFAULT_LIGHTGBM_REG_LAMBDA = 5.0
DEFAULT_LIGHTGBM_REG_ALPHA = 0.2
DEFAULT_LIGHTGBM_MAX_BIN = 127

# Leakage-safe, inner-fold smoothed target means for LightGBM only.
DEFAULT_USE_TARGET_ENCODING = True
DEFAULT_TARGET_ENCODING_ALPHA = 300.0
DEFAULT_TARGET_ENCODING_INNER_FOLDS = 5

# A three-expert LightGBM mixture learns separate regressors for low-,
# medium-, and high-hour projects. The classifier probabilities combine the
# experts; this model is blended with the existing CatBoost/LightGBM ensemble.
DEFAULT_USE_BUCKET_MIXTURE = True
DEFAULT_BUCKET_MIXTURE_WEIGHT = 0.50
DEFAULT_BUCKET_CLASSIFIER_ITERATIONS = 350
DEFAULT_BUCKET_EXPERT_ITERATIONS = (450, 400, 350)
DEFAULT_BUCKET_EXPERT_MIN_CHILD_SAMPLES = (35, 20, 10)
DEFAULT_BUCKET_THRESHOLDS = (10.0, 30.0)

# Small nearest-neighbour member validated as a 5% blend on grouped OOF and holdout.
DEFAULT_USE_KNN_BLEND = True
DEFAULT_KNN_BLEND_WEIGHT = 0.05
DEFAULT_KNN_NEIGHBORS = 8
DEFAULT_KNN_CATEGORY_SCALE = 0.35

# Remove constant, exact-duplicate, and redundant log1p-copy tree features.
DEFAULT_CLEAN_TREE_FEATURES = True

# Category-specific LightGBM specialists. The global ensemble remains the
# fallback; each covered category uses its own conservative blend weight.
DEFAULT_USE_CATEGORY_EXPERTS = True
DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHT = 0.15  # Legacy fallback for old configs.
DEFAULT_CATEGORY_EXPERT_BLEND_WEIGHTS = {
    "game": 0.20,
    "app": 0.10,
    "website": 0.00,
    "tool": 0.10,
}
DEFAULT_CATEGORY_EXPERT_ITERATIONS = DEFAULT_LIGHTGBM_ITERATIONS
DEFAULT_CATEGORY_EXPERT_SEED = RANDOM_SEED
# Stronger smoothing for specialists with noisier/smaller per-category samples.
DEFAULT_CATEGORY_EXPERT_TARGET_ENCODING_ALPHAS = {
    "game": 1000.0,
    "app": 300.0,
    "tool": 1000.0,
}
DEFAULT_CATEGORY_EXPERT_MIN_TRAIN_ROWS = 100
DEFAULT_CATEGORY_EXPERT_CATEGORIES = ("game", "app", "tool")

# Hosting-type experts: independently tested as a conservative 15% blend.
# Small hosting families retain the global ensemble to avoid noisy specialists.
DEFAULT_USE_HOST_EXPERTS = True
DEFAULT_HOST_EXPERT_BLEND_WEIGHT = 0.15
DEFAULT_HOST_EXPERT_ITERATIONS = 450
DEFAULT_HOST_EXPERT_SEED = RANDOM_SEED
DEFAULT_HOST_EXPERT_TARGET_ENCODING_ALPHA = 500.0
DEFAULT_HOST_EXPERT_MIN_TRAIN_ROWS = 150
DEFAULT_HOST_EXPERT_CATEGORIES = (
    "custom", "github-pages", "github-repo", "itch", "vercel", "hack-club"
)
