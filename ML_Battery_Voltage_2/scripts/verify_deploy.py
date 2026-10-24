"""
Run locally BEFORE pushing:  python scripts/verify_deploy.py

Checks that the web app's inference path reproduces the predictions your research
pipeline already saved in results/voltage_profile_MnBO3_Li.csv (written by
src/predict.py). If these agree, the deployed model behaves like the one you evaluated.
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from inference import Predictor  # noqa: E402

p = Predictor()
print("Loaded:", p.health())

ref_path = os.path.join(ROOT, "results", "voltage_profile_MnBO3_Li.csv")
if p.features is None or not os.path.isfile(ref_path):
    print("Skipping profile comparison (need deploy_data/ and the reference CSV).")
else:
    ref = pd.read_csv(ref_path).sort_values(["ion_concentration_x", "dft_reference_voltage_V"])
    got = pd.DataFrame(p.profile("MnBO3", "Li")["steps"]).sort_values(["x", "dft"])
    assert len(ref) == len(got), f"Row count differs: reference {len(ref)} vs web {len(got)}"
    diff = np.abs(ref["ml_predicted_voltage_V"].to_numpy() - got["ensemble"].to_numpy())
    print(f"MnBO3/Li: {len(ref)} entries, max |difference| = {diff.max():.2e} V")
    assert diff.max() < 1e-3, "Web predictions do not match the research pipeline."

# Custom-candidate smoke test: all defaults
r = p.predict_custom({})
print("Default candidate:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "models"})
print("OK")
