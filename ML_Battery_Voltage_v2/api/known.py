"""Known-material lookup, served from the precomputed parquet (no model is run per request).
Every row carries a train/test flag: predictions on 'train' rows were seen during training, so they are NOT honest accuracy."""
import bisect, numpy as np, pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from src import config as C
from .schema import Ion

router = APIRouter(prefix="/known", tags=["known materials"])
PATH = C.ROOT / "data" / "known_materials.parquet"

class KnownStore:
    def __init__(self):
        df = pd.read_parquet(PATH).reset_index(drop=True); df.insert(0, "row_id", df.index)    # row_id: stable handle for one entry
        df["formula_lc"] = df["formula"].str.lower(); self.df = df
        self.formulas = sorted(df["formula"].unique(), key=str.lower); self._lc = [f.lower() for f in self.formulas]
    def autocomplete(self, q, limit):
        q = q.lower(); i = bisect.bisect_left(self._lc, q); out = []
        while i < len(self._lc) and self._lc[i].startswith(q) and len(out) < limit: out.append(self.formulas[i]); i += 1
        if len(out) < limit:                                   # fall back to "contains" so 'PO4' finds phosphates
            out += [f for f, l in zip(self.formulas, self._lc) if q in l and f not in out][: limit - len(out)]
        return out
    def ions(self, formula):
        m = self.df[self.df["formula_lc"] == formula.lower()]
        return sorted(m["working_ion"].unique()) if len(m) else []
    def rows(self, formula, ion=None, split=None, limit=100):
        m = self.df[self.df["formula_lc"] == formula.lower()]
        if ion: m = m[m["working_ion"] == ion.value]
        if split: m = m[m["split"] == split]
        return m.head(limit)

def _row(r):
    out = dict(row_id=int(r.row_id), formula=r.formula, working_ion=r.working_ion, dft_voltage_V=round(float(r.dft_voltage_V), 3), split=r.split,
               seen_in_training=bool(r.split == "train"))
    for t in ("lite", "full"):
        p = float(getattr(r, f"pred_{t}_V")); out[t] = dict(pred_V=round(p, 3), spread_V=round(float(getattr(r, f"spread_{t}_V")), 3), error_V=round(p - float(r.dft_voltage_V), 3))
    if r.split == "train": out["note"] = "This material was in the training data; its prediction is not an honest accuracy test."
    return out

def store(request: Request) -> KnownStore:
    s = getattr(request.app.state, "known", None)
    if s is None: raise HTTPException(503, "known-material data not loaded (run: python -m src.precompute)")
    return s

@router.get("/formulas")
def formulas(request: Request, q: str = Query(..., min_length=1, max_length=40), limit: int = Query(15, ge=1, le=50)):
    return {"query": q, "formulas": store(request).autocomplete(q, limit)}

@router.get("/ions")
def ions(request: Request, formula: str = Query(..., min_length=1, max_length=40)):
    r = store(request).ions(formula)
    if not r: raise HTTPException(404, f"no known material with formula {formula!r}")
    return {"formula": formula, "ions": r}

@router.get("/materials")
def materials(request: Request, formula: str = Query(..., min_length=1, max_length=40), ion: Ion | None = None, split: str | None = Query(None, pattern="^(train|test)$"), limit: int = Query(100, ge=1, le=200)):
    m = store(request).rows(formula, ion, split, limit)
    if m.empty: raise HTTPException(404, "no matching entries")
    return {"count": len(m), "rows": [_row(r) for r in m.itertuples()]}

@router.get("/stats")
def stats(request: Request):
    """Accuracy over HELD-OUT rows only (the 'test' flag). Averaging over training rows would flatter the model."""
    df = store(request).df; te = df[df["split"] == "test"]; out = {"n_test": len(te), "n_train": int((df["split"] == "train").sum()), "note": "computed on held-out test rows only"}
    for t in ("lite", "full"):
        e = te[f"pred_{t}_V"] - te["dft_voltage_V"]; ss = ((te["dft_voltage_V"] - te["dft_voltage_V"].mean()) ** 2).sum()
        out[t] = dict(MAE=round(float(e.abs().mean()), 3), RMSE=round(float(np.sqrt((e**2).mean())), 3), R2=round(float(1 - (e**2).sum() / ss), 3),
                      MAE_by_ion={k: round(float(v), 3) for k, v in e.abs().groupby(te["working_ion"]).mean().items()})
    return out
