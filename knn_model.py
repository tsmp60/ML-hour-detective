"""Small, guarded nearest-neighbour member for Hour Detective."""
from __future__ import annotations

from typing import Iterable


KNN_NUMERIC_FEATURES = (
    "description_word_count",
    "pct_code_in_first_commit",
    "median_lines_per_commit",
    "comment_line_ratio",
    "pct_commits_weekend",
    "avg_commit_msg_length",
    "pct_generic_commit_msgs",
    "pct_primary_language",
    "active_commit_days",
    "description_to_readme_ratio",
    "lines_per_commit_author",
    "project_span_days",
    "readme_headings_per_100_words",
    "pct_commits_late_night",
    "commits_per_active_day",
)


def build_knn_preprocessor(
    categorical_columns: Iterable[str],
    category_scale: float = 0.35,
):
    """Create the fixed robust-scaled numeric + downweighted one-hot transform."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    RobustScaler(quantile_range=(10, 90)),
                ),
                list(KNN_NUMERIC_FEATURES),
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    FunctionTransformer(
                        lambda values: values * float(category_scale),
                        accept_sparse=True,
                    ),
                ),
                list(categorical_columns),
            ),
        ],
        remainder="drop",
    )


def build_knn_regressor(n_neighbors: int = 8):
    """Create the distance-weighted Euclidean KNN regressor."""
    from sklearn.neighbors import KNeighborsRegressor

    if isinstance(n_neighbors, bool) or int(n_neighbors) <= 0:
        raise ValueError("n_neighbors must be a positive integer")
    return KNeighborsRegressor(
        n_neighbors=int(n_neighbors),
        weights="distance",
        p=2,
        n_jobs=2,
    )
