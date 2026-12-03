"""Offline lookup for the 'Known material' tab: predictions of both models for every dataset row,
with a train/test flag so the UI can report errors on held-out rows only."""
import joblib, numpy as np, pandas as pd
from . import config as C
from .lib import load, blind_split
F, y, g = load(); dev, tst = blind_split(g)
raw = pd.read_csv(C.RAW, low_memory=False, usecols=["Framework Formula", "Working Ion"])
out = pd.DataFrame({"formula": raw["Framework Formula"], "working_ion": raw["Working Ion"], "dft_voltage_V": y, "split": "train"}); out.loc[tst, "split"] = "test"
for t in ("lite", "full"):
    a = joblib.load(C.MODELS/t/"model.joblib"); p, sp, _ = a["model"].predict(F, True)
    out[f"pred_{t}_V"] = p.round(3); out[f"spread_{t}_V"] = sp.round(3)
out.to_parquet(C.ROOT/"data"/"known_materials.parquet", compression="zstd"); print(out.groupby("split").size())
