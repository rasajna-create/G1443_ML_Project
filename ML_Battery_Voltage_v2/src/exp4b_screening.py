"""Screening evidence from OOF predictions: interval coverage by TRUE voltage (what a single global interval hides),
and recall/precision of 'high' and 'low' voltage calls. Stored in each artifact so the API can quote real numbers."""
import json, joblib, numpy as np, pandas as pd
from . import config as C
out = {}
for t in ("lite", "full"):
    o = pd.read_csv(C.RESULTS/f"exp4_{t}_oof.csv"); r = (o.y - o.pred).abs(); a = joblib.load(C.MODELS/t/"model.joblib"); u = a["uncertainty"]
    q = np.quantile(r, np.ceil((len(r) + 1) * .9) / len(r)); tb = pd.cut(o.y, [-100, 0, 1.5, 3, 4.5, 100], labels=["<0", "0-1.5", "1.5-3", "3-4.5", ">4.5"])
    cov = {k: dict(n=int(v["size"]), coverage=round(float(v["mean"]), 3)) for k, v in (r <= q).groupby(tb, observed=True).agg(["mean", "size"]).iterrows()}
    hi = o.y > 4.5; lo = o.y < 1.0
    high = {str(th): dict(recall=round(float((o.pred[hi] > th).mean()), 3), precision=round(float((o.y[o.pred > th] > 4.5).mean()), 3)) for th in (3.5, 4.0, 4.5)}
    low = {"1.5": dict(recall=round(float((o.pred[lo] < 1.5).mean()), 3), precision=round(float((o.y[o.pred < 1.5] < 1.0).mean()), 3))}
    u["screening"] = dict(coverage_by_true_voltage=cov, high_voltage_calls=high, low_voltage_calls=low, n_true_gt_4_5=int(hi.sum()), n_true_lt_1=int(lo.sum()))
    a["uncertainty"] = u; joblib.dump(a, C.MODELS/t/"model.joblib", compress=3); out[t] = u["screening"]
json.dump(out, open(C.RESULTS/"exp4_screening.json", "w"), indent=1); print(json.dumps(out)[:400])
