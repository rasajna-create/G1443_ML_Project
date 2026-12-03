"""Priority 3: test-blind hyperparameter search (Optuna TPE, grouped 3-fold CV inside the development set).
The blind test set and the outer-CV folds are never used for selection. Objective = MAE."""
import json, time, numpy as np, optuna
from .lib import *
from .features import select
optuna.logging.set_verbosity(optuna.logging.WARNING)
F, y, g = load(); dev, _ = blind_split(g); Fd, yd, gd = F.iloc[dev].reset_index(drop=True), y[dev], g[dev]
INNER = group_folds(gd, 3, 100)            # seed 100: independent of the outer-CV seeds 0,1
sub = np.random.RandomState(0).choice(len(yd), 3000, replace=False)   # kernel models: subsample for speed, refit later
def score(make, cols, idx=None):
    X, yy = (Fd[cols], yd) if idx is None else (Fd[cols].iloc[idx], yd[idx])
    gg = gd if idx is None else gd[idx]; maes = []
    for tr, te in group_folds(gg, 3, 100):
        maes.append(mean_absolute_error(yy[te], make().fit(X.iloc[tr], yy[tr]).predict(X.iloc[te])))
    return float(np.mean(maes))
import sys, os
TIERS = sys.argv[1:] or ["lite", "full"]
best = json.load(open(C.RESULTS/"best_params.json")) if os.path.exists(C.RESULTS/"best_params.json") else {}
for tier in TIERS:
    cols = select(F, "both", tier); t = time.time()
    def obj_g(t_):
        p = dict(learning_rate=t_.suggest_float("learning_rate", .02, .3, log=True), max_leaf_nodes=t_.suggest_int("max_leaf_nodes", 8, 96),
                 min_samples_leaf=t_.suggest_int("min_samples_leaf", 5, 60), l2_regularization=t_.suggest_float("l2_regularization", 1e-3, 30, log=True),
                 max_features=t_.suggest_float("max_features", .3, 1.0), max_iter=1000, early_stopping=True, n_iter_no_change=25, validation_fraction=.1)
        return score(lambda: gbr(cols, **p), cols)
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED)); s.optimize(obj_g, n_trials=20)
    best[f"gbr_{tier}"] = dict(params=s.best_params, cv_mae=s.best_value); print(tier, "gbr", s.best_value, s.best_params, round(time.time()-t), flush=True)
    def obj_s(t_):
        red = t_.suggest_categorical("reduce", ["pls", "none"]); n = t_.suggest_categorical("n_pls", [40, 80, 120]) if red == "pls" else 0
        p = dict(C_=t_.suggest_float("C", 1, 300, log=True), gamma=t_.suggest_float("gamma", 1e-4, 3e-2, log=True), eps=t_.suggest_float("eps", .02, .5, log=True))
        return score(lambda: svr(cols, n_pls=n, reduce=red, **p), cols, sub)
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED)); s.optimize(obj_s, n_trials=14)
    best[f"svr_{tier}"] = dict(params=s.best_params, cv_mae=s.best_value); print(tier, "svr", s.best_value, s.best_params, flush=True)
    def obj_k(t_):
        red = t_.suggest_categorical("reduce", ["pls", "none"]); n = t_.suggest_categorical("n_pls", [40, 80, 120]) if red == "pls" else 0
        p = dict(alpha=t_.suggest_float("alpha", 1e-3, 1, log=True), gamma=t_.suggest_float("gamma", 1e-4, 3e-2, log=True))
        return score(lambda: krr(cols, n_pls=n, reduce=red, **p), cols, sub)
    s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED)); s.optimize(obj_k, n_trials=14)
    best[f"krr_{tier}"] = dict(params=s.best_params, cv_mae=s.best_value); print(tier, "krr", s.best_value, s.best_params, flush=True)
    json.dump(best, open(C.RESULTS/"best_params.json", "w"), indent=1)
