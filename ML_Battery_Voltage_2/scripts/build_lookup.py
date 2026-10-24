"""
Run LOCALLY, from ML_Battery_Voltage_2/, once (and again after any retraining):

    python scripts/build_lookup.py
    python scripts/build_lookup.py --raw data/raw_voltage_dataset.csv

Featurizes every row of the raw dataset with the project's own
feature_engineering.build_feature_frame (exactly as predict.py does), keeps only
the model's feature columns, and writes a small bundle to deploy_data/:

    lookup_meta.csv       formula, ion, x (ion fraction), dft_voltage
    lookup_features.npy   float32 matrix, one row per entry, columns = feature_columns
    lookup_columns.json   the column order (checked against the model at startup)

The web app then never needs the 296-column raw CSV.
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from feature_engineering import build_feature_frame, load_raw  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw_voltage_dataset.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "deploy_data"))
    args = ap.parse_args()

    df = load_raw(args.raw)
    columns = [str(c) for c in joblib.load(os.path.join(ROOT, "models", "feature_columns.joblib"))]

    X, y, _ = build_feature_frame(df, drop_zero_variance=False)
    X = X.reindex(columns=columns, fill_value=0.0)

    meta = pd.DataFrame(
        {
            "formula": df["Framework Formula"].astype(str).str.strip().values,
            "ion": df["Working Ion"].astype(str).str.strip().values,
            "x": pd.to_numeric(df["Working-Ion Fraction (Discharged)"], errors="coerce").values,
            "dft_voltage": y.values,
        }
    )

    os.makedirs(args.out, exist_ok=True)
    meta.to_csv(os.path.join(args.out, "lookup_meta.csv"), index=False)
    np.save(os.path.join(args.out, "lookup_features.npy"), X.to_numpy(dtype=np.float32))
    with open(os.path.join(args.out, "lookup_columns.json"), "w", encoding="utf-8") as fh:
        json.dump(columns, fh)

    mb = os.path.getsize(os.path.join(args.out, "lookup_features.npy")) / 1e6
    print(f"Wrote {len(meta)} entries x {len(columns)} features to {args.out} (features file {mb:.1f} MB)")
    print(f"{meta['formula'].nunique()} distinct formulas, ions: {sorted(meta['ion'].unique())}")


if __name__ == "__main__":
    main()
