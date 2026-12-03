"""Honest uncertainty layer. Uses the SAME outer grouped CV as exp3 to get out-of-fold (OOF) predictions, then:
  1. picks an interval method (plain / spread-normalised / Mondrian-by-predicted-range) by grouped calibrate-vs-validate splits on OOF data,
  2. derives confidence-tier thresholds from OOF spread quantiles,
  3. decides from OOF data whether the applicability-domain check is informative,
  4. measures range-compression bias per predicted bin and per-ion accuracy,
  5. confirms on the blind set (confirmation only, not used to choose anything),
  6. writes everything into each model artifact. No model is retrained."""
import json, os, joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from .lib import *
from .features import select
from .stack import StackModel, makers
F, y, g = load(); dev, tst = blind_split(g); best = json.load(open(C.RESULTS/"best_params.json"))
Fd, yd, gd, Ft, yt = F.iloc[dev].reset_index(drop=True), y[dev], g[dev], F.iloc[tst].reset_index(drop=True), y[tst]
MEMBERS = {"lite": ["gbr", "lgbm", "svr"], "full": ["gbr", "svr"]}            # the stacks chosen in exp3 (on dev CV only)
ALPHA, EDGES, MIN_BIN = 0.10, [-np.inf, 1.5, 3.0, 4.5, np.inf], 150

def oof_for(tier):
    path = C.RESULTS/f"exp4_{tier}_oof.csv"
    if path.exists(): return pd.read_csv(path)
    cols, mk = makers(F, tier, best); parts = []
    for k, (tr, te) in enumerate(group_folds(gd, C.N_FOLDS, 0)):
        sm = StackModel(mk, cols).fit_base(Fd.iloc[tr], yd[tr], gd[tr]); sm.set_meta(MEMBERS[tier]); p, sp, _ = sm.predict(Fd.iloc[te], True)
        emb = lambda X: sm.base_["svr"][:-1].transform(X[sm.columns]); Etr, Ete = emb(Fd.iloc[tr]), emb(Fd.iloc[te])
        nn = NearestNeighbors(n_neighbors=6).fit(Etr); thr = np.quantile(nn.kneighbors(Etr)[0][:, 1:].mean(1), .95); d = nn.kneighbors(Ete)[0][:, :5].mean(1)
        parts.append(pd.DataFrame(dict(row=te, y=yd[te], pred=p, spread=sp, ad_ratio=d/thr, ion=Fd["Working Ion"].values[te], group=gd[te], fold=k)))
        print(tier, "fold", k, flush=True)
    o = pd.concat(parts).sort_values("row"); o.to_csv(path, index=False); return o

def merge_edges(pred, edges):
    """merge adjacent predicted-voltage bins until each has >= MIN_BIN calibration points."""
    e = list(edges)
    while True:
        cnt = np.histogram(pred, e)[0]; small = [i for i, c in enumerate(cnt) if c < MIN_BIN]
        if not small or len(e) <= 2: return e
        i = small[0]; j = i + 1 if i + 1 < len(cnt) else i - 1; del e[max(i, j)]       # drop the shared boundary
def qhat(r, a=ALPHA):
    n = len(r); return float(np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - a)) / n))) if n else np.inf
def bin_of(p, e): return np.clip(np.digitize(p, e[1:-1]), 0, len(e) - 2)

def fit_method(name, o, e):
    r = np.abs(o.y - o.pred).values; p = o.pred.values; s = o.spread.values
    if name == "plain": q = qhat(r); return lambda P, S: np.full(len(P), q)
    if name == "normalised":
        c0 = float(np.median(s)); q = qhat(r / (s + c0)); return lambda P, S: q * (S + c0)
    qs = np.array([qhat(r[bin_of(p, e) == b]) for b in range(len(e) - 1)])             # mondrian: one quantile per predicted range
    return lambda P, S: qs[bin_of(P, e)]

def choose_method(o, e, reps=30):
    """repeated grouped 50/50 split of the OOF data: calibrate on one half, validate on the other."""
    ug = o.group.unique(); res = {m: [] for m in ("plain", "normalised", "mondrian")}
    for rep in range(reps):
        rng = np.random.RandomState(rep); half = set(rng.choice(ug, len(ug)//2, replace=False)); m = o.group.isin(half).values
        for A, Bv in ((o[m], o[~m]), (o[~m], o[m])):
            for name in res:
                h = fit_method(name, A, e)(Bv.pred.values, Bv.spread.values); hit = np.abs(Bv.y - Bv.pred).values <= h; b = bin_of(Bv.pred.values, e)
                bc = [hit[b == k].mean() for k in range(len(e) - 1) if (b == k).sum() >= 30]
                res[name].append((hit.mean(), min(bc), 2*h.mean()))
    tab = pd.DataFrame({k: np.mean(v, 0) for k, v in res.items()}, index=["coverage", "worst_bin_coverage", "mean_width"]).T
    pick = tab.worst_bin_coverage.idxmax(); close = tab[tab.worst_bin_coverage >= tab.worst_bin_coverage.max() - 0.01]; pick = close.mean_width.idxmin()
    return pick, tab

summary = {}
for tier in ("lite", "full"):
    o = oof_for(tier); e = merge_edges(o.pred.values, EDGES); r = np.abs(o.y - o.pred).values
    method, tab = choose_method(o, e); tab.round(4).to_csv(C.RESULTS/f"exp4_{tier}_interval_methods.csv")
    # confidence tiers from OOF spread quantiles (documented cut points: 40th and 80th percentile)
    t1, t2 = np.quantile(o.spread, [.4, .8]); tier_of = lambda s: np.where(s <= t1, "higher", np.where(s <= t2, "medium", "lower"))
    ot = tier_of(o.spread.values); tiers = {k: dict(oof_MAE=float(r[ot == k].mean()), n=int((ot == k).sum())) for k in ("higher", "medium", "lower")}
    # applicability domain: informative only if it separates error in OOF data
    out = o.ad_ratio.values > 1; rho = float(spearmanr(o.ad_ratio, r)[0]); ratio = float(r[out].mean() / r[~out].mean()) if out.sum() >= 50 else None
    ad_ok = bool(ratio is not None and rho >= 0.10 and ratio >= 1.25)
    # range compression + per-ion accuracy (OOF)
    pb = bin_of(o.pred.values, e); labs = [f"{e[k]:g} to {e[k+1]:g}" for k in range(len(e) - 1)]
    bias = [dict(range=labs[k], n=int((pb == k).sum()), mean_true_minus_pred=float((o.y - o.pred).values[pb == k].mean()), MAE=float(r[pb == k].mean())) for k in range(len(e) - 1)]
    ions = {i: dict(n=int((o.ion == i).sum()), MAE=float(r[o.ion == i].mean()), R2=float(1 - ((o.y - o.pred)[o.ion == i]**2).sum() / ((o.y[o.ion == i] - o.y[o.ion == i].mean())**2).sum())) for i in o.ion.unique()}
    # final calibration on ALL OOF, then confirm on blind
    f = fit_method(method, o, e); art = joblib.load(C.MODELS/tier/"model.joblib"); sm = art["model"]
    pt, spt, _ = sm.predict(Ft, True); h = f(pt, spt); hit = np.abs(yt - pt) <= h; bt = bin_of(pt, e)
    Ete = sm.base_["svr"][:-1].transform(Ft[sm.columns]); nn = NearestNeighbors(n_neighbors=5).fit(art["ad_embed_train"]); dt = nn.kneighbors(Ete)[0].mean(1); ob = dt > art["ad_threshold"]
    blind = dict(coverage=float(hit.mean()), mean_width=float(2*h.mean()), coverage_by_predicted_range={labs[k]: dict(n=int((bt == k).sum()), coverage=float(hit[bt == k].mean())) for k in range(len(e)-1) if (bt == k).sum() >= 10},
                 coverage_by_ion={i: dict(n=int(m.sum()), coverage=float(hit[m].mean())) for i in np.unique(Ft["Working Ion"]) for m in [Ft["Working Ion"].values == i] if m.sum() >= 10},
                 tier_MAE={k: float(np.abs(yt - pt)[tier_of(spt) == k].mean()) for k in tiers}, ad_MAE_in=float(np.abs(yt-pt)[~ob].mean()), ad_MAE_out=float(np.abs(yt-pt)[ob].mean()))
    unc = dict(method=method, alpha=ALPHA, edges=[float(x) if np.isfinite(x) else None for x in e], quantiles_by_bin=[float(f(np.array([(e[k] + e[k+1]) / 2 if np.isfinite(e[k]) and np.isfinite(e[k+1]) else (e[k+1] - 1 if not np.isfinite(e[k]) else e[k] + 1)]), np.array([0.0]))[0]) for k in range(len(e) - 1)] if method == "mondrian" else None,
               plain_q=qhat(r), norm_c0=float(np.median(o.spread)), norm_q=qhat(r / (o.spread.values + np.median(o.spread))),
               tier_cuts=[float(t1), float(t2)], tiers=tiers, ad_informative=ad_ok, ad_threshold=float(art["ad_threshold"]), range_bias=bias, ion_context=ions,
               overall_oof_MAE=float(r.mean()), spearman_spread_error=float(spearmanr(o.spread, r)[0]), spearman_ad_error=rho)
    art["uncertainty"] = unc; art["version"] = C.MODEL_VERSION; joblib.dump(art, C.MODELS/tier/"model.joblib", compress=3)
    summary[tier] = dict(chosen_method=method, method_comparison=tab.round(4).to_dict("index"), tier_cuts=[float(t1), float(t2)], tiers=tiers, ad_informative=ad_ok, ad_oof=dict(spearman=rho, mae_ratio_out_in=ratio, n_out=int(out.sum())),
                         range_bias=bias, ion_context=ions, blind_confirmation=blind, spearman_spread_error_oof=float(spearmanr(o.spread, r)[0]))
    json.dump(summary, open(C.RESULTS/"exp4_summary.json", "w"), indent=1); print(tier, json.dumps(summary[tier], indent=1), flush=True)
