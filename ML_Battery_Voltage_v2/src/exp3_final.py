"""Stack ablation (nested, grouped), blind-test evaluation (used ONCE), per-ion / per-voltage breakdowns,
uncertainty calibration, applicability domain, artifact export. Runs for the lite and full tiers."""
import json, time, joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from .lib import *
from .features import select
from .stack import StackModel, makers
F, y, g = load(); dev, tst = blind_split(g); best = json.load(open(C.RESULTS/"best_params.json"))
Fd, yd, gd, Ft, yt = F.iloc[dev].reset_index(drop=True), y[dev], g[dev], F.iloc[tst].reset_index(drop=True), y[tst]
VARIANTS = {"gbr+svr+krr": ["gbr", "svr", "krr"], "gbr+svr": ["gbr", "svr"], "gbr+lgbm+svr": ["gbr", "lgbm", "svr"],
            "gbr+lgbm+svr+krr": ["gbr", "lgbm", "svr", "krr"], "gbr_only": ["gbr"]}
def seg(df, p, yv):
    rows = []
    for ion, m in df.groupby("Working Ion").indices.items(): rows.append(dict(segment="ion", level=ion, n=len(m), **metrics(yv[m], p[m])))
    bins = pd.cut(yv, C.VOLTAGE_BINS, labels=["<0", "0-1.5", "1.5-3", "3-4.5", ">4.5"])
    for lab in bins.categories:
        m = np.where(bins == lab)[0]
        if len(m): rows.append(dict(segment="voltage", level=str(lab), n=len(m), MAE=float(np.mean(np.abs(yv[m]-p[m]))), bias=float(np.mean(p[m]-yv[m]))))
    return rows
summary = {}
for tier in ("lite", "full"):
    t0 = time.time(); cols, mk = makers(F, tier, best); out = {}
    # ---- nested CV: outer grouped folds; inner grouped OOF for the meta learner ----
    oof = {v: np.zeros(len(yd)) for v in VARIANTS}; oof_sp = {v: np.zeros(len(yd)) for v in VARIANTS}; base_oof = {n: np.zeros(len(yd)) for n in mk}
    fold_m = {v: [] for v in VARIANTS}
    for k, (tr, te) in enumerate(group_folds(gd, C.N_FOLDS, 0)):
        sm = StackModel(mk, cols).fit_base(Fd.iloc[tr], yd[tr], gd[tr]); B = sm.base_predict(Fd.iloc[te])
        for n in mk: base_oof[n][te] = B[n].values
        for v, mem in VARIANTS.items():
            sm.set_meta(mem); p, sp, _ = sm.predict(Fd.iloc[te], True); oof[v][te] = p; oof_sp[v][te] = sp; fold_m[v].append(metrics(yd[te], p))
        print(tier, "outer fold", k, round(time.time()-t0), flush=True)
    cvrows = [dict(tier=tier, model=n, **metrics(yd, base_oof[n])) for n in mk]
    for v in VARIANTS:
        d = pd.DataFrame(fold_m[v]); cvrows.append(dict(tier=tier, model="stack:"+v, R2=d.R2.mean(), R2_std=d.R2.std(), MAE=d.MAE.mean(), MAE_std=d.MAE.std(), RMSE=d.RMSE.mean()))
    pd.DataFrame(cvrows).to_csv(C.RESULTS/f"exp3_{tier}_cv.csv", index=False)
    # simplest stack within one MAE-std of the best (parsimony rule, chosen on dev CV only)
    sc = {v: np.mean([m["MAE"] for m in fold_m[v]]) for v in VARIANTS}; b = min(sc, key=sc.get)
    thr = sc[b] + np.std([m["MAE"] for m in fold_m[b]])/np.sqrt(C.N_FOLDS)
    chosen = min([v for v in VARIANTS if sc[v] <= thr], key=lambda v: (len(VARIANTS[v]), sc[v])); print(tier, "chosen stack:", chosen, sc, flush=True)
    # ---- uncertainty analysis on dev out-of-fold predictions ----
    r = np.abs(yd - oof[chosen]); sp = oof_sp[chosen]
    rho = spearmanr(sp, r)[0]; qb = pd.qcut(sp, 5, duplicates="drop")
    pd.DataFrame({"spread_bin": qb.astype(str), "abs_err": r}).groupby("spread_bin").abs_err.agg(["mean", "count"]).reset_index().to_csv(C.RESULTS/f"exp3_{tier}_spread_vs_error.csv", index=False)
    # ---- final fit on the whole development set; blind test touched here, once ----
    sm = StackModel(mk, cols).fit_base(Fd, yd, gd); sm.set_meta(VARIANTS[chosen]); p, spt, B = sm.predict(Ft, True)
    for n in mk: cvrows.append(dict(tier=tier, model="BLIND:"+n, **metrics(yt, B[n].values)))
    cvrows.append(dict(tier=tier, model="BLIND:stack:"+chosen, **metrics(yt, p)))
    # split-conformal intervals calibrated on dev OOF residuals (grouped), normalised by model spread
    c0 = float(np.median(sp)); s_norm = r / (sp + c0); alpha = 0.10; n = len(s_norm)
    q = float(np.quantile(s_norm, min(1, np.ceil((n+1)*(1-alpha))/n))); lo, hi = p - q*(spt + c0), p + q*(spt + c0)
    q_plain = float(np.quantile(r, min(1, np.ceil((n+1)*(1-alpha))/n)))
    cover_n, cover_p = float(np.mean((yt >= lo) & (yt <= hi))), float(np.mean(np.abs(yt - p) <= q_plain))
    # applicability domain: kNN distance in the SVR PLS space
    sp_pipe = sm.base_["svr"]; emb = lambda X: sp_pipe[:-1].transform(X[sm.columns])
    Etr, Ete = emb(Fd), emb(Ft); nn = NearestNeighbors(n_neighbors=6).fit(Etr)
    dtr = nn.kneighbors(Etr)[0][:, 1:].mean(1); dte = nn.kneighbors(Ete)[0][:, :5].mean(1); ad_thr = float(np.quantile(dtr, .95)); out_d = dte > ad_thr
    ad = dict(threshold=ad_thr, frac_out_of_domain=float(out_d.mean()), mae_in=float(np.mean(np.abs(yt-p)[~out_d])), mae_out=float(np.mean(np.abs(yt-p)[out_d])) if out_d.any() else None,
              spearman_dist_err=float(spearmanr(dte, np.abs(yt-p))[0]), spearman_spread_err_blind=float(spearmanr(spt, np.abs(yt-p))[0]))
    pd.DataFrame(seg(Ft, p, yt)).assign(tier=tier, model="stack").to_csv(C.RESULTS/f"exp3_{tier}_segments_blind.csv", index=False)
    pd.DataFrame(seg(Fd, oof[chosen], yd)).assign(tier=tier, model="stack_oof").to_csv(C.RESULTS/f"exp3_{tier}_segments_cv.csv", index=False)
    pd.DataFrame(cvrows).to_csv(C.RESULTS/f"exp3_{tier}_cv.csv", index=False)
    # voltage-range weighting experiment (single GBR, dev CV) - does up-weighting the tails help?
    gp = dict(best[f"gbr_{tier}"]["params"], max_iter=1000, early_stopping=True, n_iter_no_change=25, validation_fraction=.1); wr = {}
    for wname in ("none", "inv_density"):
        pw = np.zeros(len(yd))
        for tr, te in group_folds(gd, 5, 0):
            w = None
            if wname == "inv_density":
                bn = pd.cut(yd[tr], C.VOLTAGE_BINS, labels=False); cnt = pd.Series(bn).value_counts(); w = np.minimum(1/ (pd.Series(bn).map(cnt).values/len(bn)), 8.0)
            m = gbr(cols, **gp); m.fit(Fd.iloc[tr][cols], yd[tr], m__sample_weight=w); pw[te] = m.predict(Fd.iloc[te][cols])
        wr[wname] = dict(metrics(yd, pw), tail_MAE_lt0=float(np.mean(np.abs(yd-pw)[yd < 0])), tail_MAE_gt4_5=float(np.mean(np.abs(yd-pw)[yd > 4.5])))
    # ---- persist deployable artifact (final model trained on development set only) ----
    sm.makers = None   # lambdas are not picklable; only fitted estimators are needed at serving time
    w_meta = dict(zip(VARIANTS[chosen], map(float, sm.meta_.coef_))); (C.MODELS/tier).mkdir(exist_ok=True, parents=True)
    joblib.dump(dict(model=sm, columns=cols, categories={c: sorted(Fd[c].astype(str).unique().tolist()) for c in C.CAT if c != "space_group_number"},
                     ad_embed_train=Etr.astype(np.float32), ad_threshold=ad_thr, conformal_q=q, conformal_c=c0, conformal_q_plain=q_plain,
                     version=C.MODEL_VERSION, trained=pd.Timestamp.today().strftime("%Y-%m-%d"), n_train=len(yd), tier=tier,
                     defaults=dict(Fd[cols].mode().iloc[0].to_dict())), C.MODELS/tier/"model.joblib", compress=3)
    summary[tier] = dict(chosen=chosen, meta_weights=w_meta, meta_intercept=float(sm.meta_.intercept_), spread_error_spearman_cv=float(rho), conformal_q=q,
                         conformal_cov_normalised_blind=cover_n, conformal_cov_plain_blind=cover_p, mean_halfwidth_normalised=float(np.mean(q*(spt+c0))), plain_halfwidth=q_plain,
                         applicability_domain=ad, weighting=wr, blind_metrics=metrics(yt, p), n_blind=len(yt), n_dev=len(yd), minutes=round((time.time()-t0)/60, 1))
    json.dump(summary, open(C.RESULTS/"exp3_summary.json", "w"), indent=1); print(tier, json.dumps(summary[tier], indent=1), flush=True)
