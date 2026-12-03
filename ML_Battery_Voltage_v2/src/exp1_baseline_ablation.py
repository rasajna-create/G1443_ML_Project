"""Priority 1,2,4: repeated grouped CV, paper-baseline reproduction, feature-family ablation, Na/K held-out ion test.
Only the development set is used here; the blind test set is never loaded."""
import json, time, numpy as np, pandas as pd
from .lib import *
from .features import select
F, y, g = load(); dev, _ = blind_split(g); Fd, yd, gd = F.iloc[dev].reset_index(drop=True), y[dev], g[dev]
rows = []
def cv(name, make, cols, tag):
    t = time.time(); per = []
    for r in range(C.N_REPEATS):
        for tr, te in group_folds(gd, C.N_FOLDS, r):
            p = make().fit(Fd.iloc[tr][cols], yd[tr]).predict(Fd.iloc[te][cols]); per.append(metrics(yd[te], p))
    d = pd.DataFrame(per); rows.append(dict(experiment=tag, model=name, n_feat=len(cols), **{f"{k}_mean": d[k].mean() for k in d}, **{f"{k}_std": d[k].std() for k in d}))
    print(rows[-1], round(time.time()-t), flush=True); pd.DataFrame(rows).to_csv(C.RESULTS/"exp1_cv.csv", index=False)

# 2) paper baseline: element-amount features + structure + DFT fields, PCA(80), DNN/SVR/KRR with default settings
cols = select(F, "presence", "full")
cv("DNN (PCA80)", lambda: dnn(cols), cols, "paper_baseline")
cv("SVR (PCA80)", lambda: svr(cols, reduce="pca", C_=1.0, gamma="scale"), cols, "paper_baseline")
cv("KRR (PCA80)", lambda: krr(cols, reduce="pca", alpha=1.0, gamma=0.003), cols, "paper_baseline")
# 4) feature ablation, lite vs full, with the improved per-model preprocessing
for tier in ("lite", "full"):
    for fam in ("presence", "magpie", "both"):
        cols = select(F, fam, tier)
        cv("GBR", lambda: gbr(cols), cols, f"ablation_{tier}_{fam}")
        cv("SVR (PLS80)", lambda: svr(cols), cols, f"ablation_{tier}_{fam}")
# 1) held-out Na/K: train on the other six ions, test on Na+K (development rows only)
ion = Fd["Working Ion"].values; te = np.where(np.isin(ion, ["Na", "K"]))[0]; tr = np.where(~np.isin(ion, ["Na", "K"]))[0]
out = []
for tier in ("lite", "full"):
    for fam in ("presence", "magpie", "both"):
        cols = select(F, fam, tier)
        for nm, mk in (("GBR", gbr), ("SVR (PLS80)", svr)):
            p = mk(cols).fit(Fd.iloc[tr][cols], yd[tr]).predict(Fd.iloc[te][cols])
            out.append(dict(tier=tier, family=fam, model=nm, **metrics(yd[te], p))); print(out[-1], flush=True)
pd.DataFrame(out).to_csv(C.RESULTS/"exp1_naK_heldout.csv", index=False)
