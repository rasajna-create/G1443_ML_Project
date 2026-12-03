"""Grouped stacking ensemble. Base-model out-of-fold predictions come from GROUPED inner folds, and the
meta-learner is non-negative RidgeCV, so weights are interpretable and near-duplicate hosts cannot
leak between inner train/validation."""
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from . import config as C
from .lib import gbr, svr, krr, pre_tree, group_folds
from .features import select

def lgbm(cols, p):
    pre, _ = pre_tree(cols)
    return Pipeline([("pre", pre), ("m", LGBMRegressor(n_estimators=500, learning_rate=min(p.get("learning_rate", .05), .08), num_leaves=p.get("max_leaf_nodes", 31),
                     min_child_samples=p.get("min_samples_leaf", 20), reg_lambda=p.get("l2_regularization", 1.0), colsample_bytree=p.get("max_features", .8),
                     subsample=.8, subsample_freq=1, random_state=C.SEED, n_jobs=2, verbose=-1))])

def makers(F, tier, best):
    both, mag = select(F, "both", tier), select(F, "magpie", tier)
    pg, ps, pk = best[f"gbr_{tier}"]["params"], best[f"svr_{tier}"]["params"], best[f"krr_{tier}"]["params"]
    gp = dict(pg, max_iter=1000, early_stopping=True, n_iter_no_change=25, validation_fraction=.1)
    def sv(): return svr(mag, n_pls=ps.get("n_pls", 0), reduce=ps["reduce"], C_=ps["C"], gamma=ps["gamma"], eps=ps["eps"])
    def kr(): return krr(mag, n_pls=pk.get("n_pls", 0), reduce=pk["reduce"], alpha=pk["alpha"], gamma=pk["gamma"])
    return both, {"gbr": lambda: gbr(both, **gp), "lgbm": lambda: lgbm(both, pg), "svr": sv, "krr": kr}

class StackModel:
    def __init__(self, makers, columns, seed=C.SEED):
        self.makers, self.columns, self.seed = makers, columns, seed
    def fit_base(self, X, y, groups, inner=5):
        self.y_ = y; X = X[self.columns]; self.names_ = list(self.makers); self.oof_ = np.zeros((len(y), len(self.names_)))
        for tr, te in group_folds(groups, inner, self.seed):
            for j, n in enumerate(self.names_): self.oof_[te, j] = self.makers[n]().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        self.base_ = {n: self.makers[n]().fit(X, y) for n in self.names_}; return self
    def set_meta(self, members):
        self.members_ = list(members); idx = [self.names_.index(m) for m in members]
        g = GridSearchCV(Ridge(positive=True), {"alpha": np.logspace(-3, 1, 9)}, cv=5).fit(self.oof_[:, idx], self.y_)
        self.meta_ = g.best_estimator_; return self
    def base_predict(self, X):
        X = X[self.columns]; return pd.DataFrame({n: m.predict(X) for n, m in self.base_.items()}, index=X.index)
    def predict(self, X, return_base=False):
        B = self.base_predict(X); p = self.meta_.predict(B[self.members_].values)
        if not return_base: return p
        return p, B[self.members_].max(axis=1).values - B[self.members_].min(axis=1).values, B
