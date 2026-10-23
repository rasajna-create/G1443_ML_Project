"""
Preprocessing pipeline: train/test split, feature scaling, and
per-model-family dimensionality handling.

FINAL ARCHITECTURE (revised after comparing PCA vs. no-reduction vs. PLS
across all four models - see README "Why per-model preprocessing"):

  - DNN and Gradient Boosting (tree-based): trained on the full set of
    scaled raw features. Neither algorithm computes pairwise distances in
    feature space, so they do not suffer the curse-of-dimensionality that
    motivates PCA, and a global linear rotation of the inputs costs them
    real signal (verified empirically - see improvement.py / README) for
    no benefit.
  - SVR and KRR (RBF-kernel, distance-based): trained on a *supervised*
    dimensionality reduction (PLS - Partial Least Squares), not PCA. PCA
    picks directions that maximize variance in X alone, blind to the
    target; with ~196 sparse, mostly-zero composition/oxidation columns,
    that wastes components on noise. PLS instead picks directions that
    maximize covariance with y, which both reduces dimensionality (fixing
    the distance-metric dilution that hurts RBF kernels in high-D sparse
    spaces) AND keeps the components that actually predict voltage.
    Empirically this outperforms PCA for both SVR and KRR on this dataset.

The original fit_pca/explained_variance_table helpers are kept (not
removed) since the PCA-vs-no-PCA comparison is itself part of the
documented research findings (see notebooks/03_normalization_pca.ipynb),
but the production pipeline in run_pipeline.py now uses
build_dual_pipeline() below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class PLSTransformer(BaseEstimator, TransformerMixin):
    """
    Thin sklearn-compatible wrapper around PLSRegression that behaves as a
    pure feature transformer (X -> X_scores only).

    This exists because `PLSRegression.fit_transform(X, y)` returns a
    `(x_scores, y_scores)` TUPLE when y is not None. Inside a `Pipeline`,
    every step's `fit_transform` is called with `y` passed through, so
    using a raw `PLSRegression` as a pipeline step silently produces a
    3-D/tuple output and breaks downstream estimators (confirmed while
    building the stacking ensemble - see README). Wrapping it so `.fit`
    stores a private `PLSRegression` and `.transform` always calls its
    `.transform(X)` (never `.fit_transform`) avoids the bug entirely, and
    makes the object `Pipeline`/`GridSearchCV`/`StackingRegressor`-safe
    and joblib-picklable (it's a module-level class, not a closure).
    """

    def __init__(self, n_components: int = 80):
        self.n_components = n_components

    def fit(self, X, y=None):
        n_components = min(self.n_components, X.shape[0], X.shape[1])
        self.pls_ = PLSRegression(n_components=n_components)
        self.pls_.fit(X, y)
        return self

    def transform(self, X):
        return self.pls_.transform(X)


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.10, random_state: int = 42):
    """90/10 train/holdout split, matching the paper's T-set / H-set."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


# ---------------------------------------------------------------------------
# PCA (retained for the documented PCA-vs-PLS comparison; not used in the
# production pipeline for any model as of the final architecture)
# ---------------------------------------------------------------------------

def fit_pca(X_train_scaled: np.ndarray, n_components: int = 80) -> PCA:
    n_components = min(n_components, X_train_scaled.shape[0], X_train_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_train_scaled)
    return pca


def explained_variance_table(pca: PCA) -> pd.DataFrame:
    cum = np.cumsum(pca.explained_variance_ratio_)
    return pd.DataFrame(
        {
            "component": np.arange(1, len(cum) + 1),
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": cum,
        }
    )


# ---------------------------------------------------------------------------
# PLS (supervised dimensionality reduction - used for SVR/KRR)
# ---------------------------------------------------------------------------

def fit_pls(X_train_scaled: np.ndarray, y_train: np.ndarray, n_components: int = 20) -> PLSRegression:
    n_components = min(n_components, X_train_scaled.shape[0], X_train_scaled.shape[1])
    pls = PLSRegression(n_components=n_components)
    pls.fit(X_train_scaled, y_train)
    return pls


# ---------------------------------------------------------------------------
# Production pipeline: one train/test split, two parallel feature
# representations derived from it.
# ---------------------------------------------------------------------------

def build_dual_pipeline(X: pd.DataFrame, y: pd.Series, n_pls_components: int = 80):
    # n_pls_components=80 (re-tuned via grid search; see improvement.py /
    # README "Pushing SVR/KRR toward R^2 >= 0.9") - the original 20 was a
    # reasonable first guess but left accuracy on the table.
    """
    Split once, then produce two feature representations from the SAME
    split (so every model is evaluated on the exact same held-out rows):

      - "raw_scaled": StandardScaler only -> for DNN and Gradient Boosting.
      - "pls": StandardScaler -> PLS(n_pls_components) -> for SVR and KRR.

    Both the scaler and the PLS transform are fit ONLY on the training
    split (guide Step 6's no-leakage rule).
    """
    X_train, X_test, y_train, y_test = split_data(X, y)

    scaler = fit_scaler(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pls = fit_pls(X_train_scaled, y_train.values, n_components=n_pls_components)
    X_train_pls = pls.transform(X_train_scaled)
    X_test_pls = pls.transform(X_test_scaled)

    data = {
        "raw_scaled": {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
        },
        "pls": {
            "X_train": X_train_pls,
            "X_test": X_test_pls,
        },
        "y_train": y_train.values,
        "y_test": y_test.values,
    }
    artifacts = {
        "scaler": scaler,
        "pls": pls,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
    }
    return data, artifacts


# Backwards-compatible alias used by earlier notebooks/scripts that still
# want the plain PCA pipeline for the documented PCA-vs-PLS comparison.
def build_pipeline(X: pd.DataFrame, y: pd.Series, n_components: int = 80):
    X_train, X_test, y_train, y_test = split_data(X, y)

    scaler = fit_scaler(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = fit_pca(X_train_scaled, n_components=n_components)
    X_train_pca = pca.transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    artifacts = {
        "scaler": scaler,
        "pca": pca,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
    }
    return X_train_pca, X_test_pca, y_train.values, y_test.values, artifacts


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")
    from feature_engineering import build_feature_frame, load_raw

    df = load_raw("../data/raw_voltage_dataset.csv")
    X, y, report = build_feature_frame(df)
    data, artifacts = build_dual_pipeline(X, y)
    print("raw_scaled train/test:", data["raw_scaled"]["X_train"].shape, data["raw_scaled"]["X_test"].shape)
    print("pls train/test:", data["pls"]["X_train"].shape, data["pls"]["X_test"].shape)
