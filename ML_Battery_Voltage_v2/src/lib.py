"""Splits, pipelines and metrics. Every preprocessing step lives INSIDE a Pipeline, so each CV fold
refits scaler / encoder / PLS / PCA on its own training data (leakage-proof by construction)."""
import numpy as np, pandas as pd, warnings
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, StackingRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error
from . import config as C
warnings.filterwarnings("ignore")

# ---------- data / splits ----------
def load():
    F = pd.read_parquet(C.FEATS)
    return F, F[C.TARGET].values, F["group"].values

def group_folds(groups, n_folds, seed):
    """Random, size-balanced GroupKFold (different assignment per seed -> repeated grouped CV)."""
    rng = np.random.RandomState(seed)
    ug, cnt = np.unique(groups, return_counts=True)
    order = rng.permutation(len(ug)); order = order[np.argsort(-cnt[order], kind="stable")]
    load = np.zeros(n_folds); fold_of = {}
    for i in order:
        f = int(np.argmin(load + rng.rand(n_folds)*1e-6)); fold_of[ug[i]] = f; load[f] += cnt[i]
    fid = np.array([fold_of[g] for g in groups])
    return [(np.where(fid != k)[0], np.where(fid == k)[0]) for k in range(n_folds)]

def blind_split(groups, seed=C.SEED):
    ug = np.unique(groups); rng = np.random.RandomState(seed); te_g = set(rng.choice(ug, int(len(ug)*C.BLIND_FRACTION), replace=False))
    m = np.array([g in te_g for g in groups]); return np.where(~m)[0], np.where(m)[0]

def metrics(y, p):
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(np.mean((y-p)**2))))

# ---------- preprocessing ----------
def split_cols(cols):
    cat = [c for c in cols if c in C.CAT]; return cat, [c for c in cols if c not in cat]

def pre_tree(cols):
    cat, num = split_cols(cols)
    return ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cat)],
                             remainder="passthrough", verbose_feature_names_out=False), len(cat)

def pre_kernel(cols):
    cat, num = split_cols(cols)
    return ColumnTransformer([("cat", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist", sparse_output=False), cat),
                              ("num", StandardScaler(), num)])

class PLSTransformer(BaseEstimator, TransformerMixin):
    """PLSRegression exposed as fit/transform so it works inside a Pipeline (target used only in fit)."""
    def __init__(self, n_components=80): self.n_components = n_components
    def fit(self, X, y):
        self.pls_ = PLSRegression(min(self.n_components, X.shape[1], X.shape[0]-1), scale=False).fit(X, y); return self
    def transform(self, X): return self.pls_.transform(X)

# ---------- models ----------
def gbr(cols, **kw):
    pre, ncat = pre_tree(cols)
    p = dict(max_iter=300, random_state=C.SEED); p.update(kw)
    return Pipeline([("pre", pre), ("m", HGB(categorical_features=list(range(ncat)) or None, **p))])

def svr(cols, n_pls=80, C_=50, gamma=0.003, eps=0.1, reduce="pls"):
    steps = [("pre", pre_kernel(cols))]
    if reduce == "pls": steps.append(("red", PLSTransformer(n_pls)))
    elif reduce == "pca": steps.append(("red", PCA(n_pls, random_state=C.SEED)))
    return Pipeline(steps + [("m", SVR(C=C_, gamma=gamma, epsilon=eps))])

def krr(cols, n_pls=80, alpha=0.01, gamma=0.003, reduce="pls"):
    steps = [("pre", pre_kernel(cols))]
    if reduce == "pls": steps.append(("red", PLSTransformer(n_pls)))
    elif reduce == "pca": steps.append(("red", PCA(n_pls, random_state=C.SEED)))
    return Pipeline(steps + [("m", KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma))])

def nys(cols, n_pls=80, alpha=1.0, gamma=0.003, n_comp=800):
    return Pipeline([("pre", pre_kernel(cols)), ("red", PLSTransformer(n_pls)),
                     ("nys", Nystroem(gamma=gamma, n_components=n_comp, random_state=C.SEED)), ("m", Ridge(alpha=alpha))])

def dnn(cols, reduce="pca", n=80):
    steps = [("pre", pre_kernel(cols))]
    if reduce == "pca": steps.append(("red", PCA(n, random_state=C.SEED)))
    return Pipeline(steps + [("m", MLPRegressor(hidden_layer_sizes=(256, 128, 64), early_stopping=True, max_iter=300, random_state=C.SEED))])

def stack(members, cv=5, passthrough=False, final=None):
    return StackingRegressor(members, final_estimator=final or RidgeCV(alphas=np.logspace(-3, 1, 9)),
                             cv=cv, n_jobs=2, passthrough=passthrough)

def cv_predict(make, F, y, groups, cols, folds):
    """Out-of-fold predictions over a list of (train, test) index pairs."""
    oof = np.full(len(y), np.nan); X = F[cols]
    for tr, te in folds:
        oof[te] = make().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return oof
