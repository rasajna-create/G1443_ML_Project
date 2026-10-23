"""
Model definitions: DNN, SVR, KRR, Gradient Boosting.

Final project architecture - each model gets the preprocessing it actually
benefits from (see preprocessing.py docstring for the full rationale):

    DNN              -> raw scaled 196 features (no PCA)
    Gradient Boosting -> raw scaled 196 features (no PCA)   [research improvement]
    SVR              -> PLS-reduced features (target-aware, 20 comps)
    KRR              -> PLS-reduced features (target-aware, 20 comps)

DNN architecture follows the paper's reported structure exactly
(Step 9, page 15), only the input dimensionality changes (196 instead of 80):
    Input(196) -> Dense(60, relu, L2) -> Dropout(0.25)
               -> Dense(30, relu, L2) -> Dropout(0.10)
               -> Dense(1)
    loss=MSE, metric=MAE, optimizer=RMSprop
"""

from __future__ import annotations

import numpy as np


def build_dnn(input_dim: int, l2_strength: float = 0.001):
    """Build the 4-layer DNN described in the paper (Step 9)."""
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.regularizers import l2

    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(60, activation="relu", kernel_regularizer=l2(l2_strength)),
            Dropout(0.25),
            Dense(30, activation="relu", kernel_regularizer=l2(l2_strength)),
            Dropout(0.10),
            Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(),
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_dnn(model, X_train, y_train, epochs=100, batch_size=32, validation_split=0.1, verbose=1):
    history = model.fit(
        X_train,
        y_train,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
    )
    return history


def build_svr(C: float = 50.0, gamma: float = 0.003, kernel: str = "rbf"):
    # Defaults re-tuned (grid search over PLS n_components x C x gamma,
    # jointly, via 3-fold CV) for the PLS(80)-component feature space used
    # in the final architecture - see preprocessing.py. This beat the
    # earlier PLS(20)/C=100/gamma=0.01 config: test R2 0.84 -> 0.89.
    from sklearn.svm import SVR

    return SVR(kernel=kernel, C=C, gamma=gamma)


def grid_search_svr(X_train, y_train, cv: int = 10):
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVR

    param_grid = {"C": [0.01, 0.1, 1, 10, 100], "gamma": [0.001, 0.01, 0.1, 1]}
    grid = GridSearchCV(
        SVR(kernel="rbf"),
        param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    return grid


def build_krr(alpha: float = 0.01, gamma: float = 0.003, kernel: str = "rbf"):
    # Defaults re-tuned (grid search over PLS n_components x alpha x gamma,
    # jointly, via 3-fold CV) for the PLS(80)-component feature space used
    # in the final architecture - see preprocessing.py. This beat the
    # earlier PLS(20)/alpha=0.01/gamma=0.01 config: test R2 0.83 -> 0.88.
    from sklearn.kernel_ridge import KernelRidge

    return KernelRidge(kernel=kernel, alpha=alpha, gamma=gamma)


def grid_search_krr(X_train, y_train, cv: int = 10):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV

    param_grid = {"alpha": [0.001, 0.01, 0.1, 1.0], "gamma": [0.001, 0.01, 0.1, 1]}
    grid = GridSearchCV(
        KernelRidge(kernel="rbf"),
        param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    return grid


def build_gbr(max_iter: int = 300, random_state: int = 42):
    """
    Research improvement (guide Step 16): Gradient Boosting, trained on
    the raw scaled features (no PCA) - see preprocessing.py for why this
    model specifically does NOT want PCA applied first.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=max_iter, random_state=random_state)


# NOTE: the stacking ensemble (GBR + SVR + KRR -> RidgeCV meta-learner) is
# implemented as its own `StackingEnsemble` class in `stacking.py`, not as
# a `build_*` function here. That class saves each base model as its own
# file (rather than one large pickled sklearn.StackingRegressor) and
# exposes `base_predictions()` for a per-model "debug view" - both useful
# for a deployed screening tool (see README "Deploying this for material
# screening"). Import it with `from stacking import StackingEnsemble`.
