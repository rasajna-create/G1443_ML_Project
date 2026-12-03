"""Train/serve skew guard: the serving path must reproduce the training features and the precomputed predictions."""
import joblib, numpy as np, pandas as pd, pytest
from src import config as C
pytestmark = pytest.mark.skipif(not ((C.MODELS/"lite"/"model.joblib").exists() and C.RAW.exists()), reason="needs trained models and data/raw.csv")
from api.service import Service
from api.schema import Material

@pytest.fixture(scope="module")
def stuff():
    raw = pd.read_csv(C.RAW, low_memory=False); F = pd.read_parquet(C.FEATS); K = pd.read_parquet(C.ROOT/"data"/"known_materials.parquet")
    return raw, F, K, {t: joblib.load(C.MODELS/t/"model.joblib") for t in ("lite", "full")}, np.random.RandomState(0).choice(len(raw), 200, replace=False)

@pytest.mark.parametrize("tier", ["lite", "full"])
def test_features_match_training_one_row_at_a_time(stuff, tier):
    raw, F, K, A, idx = stuff; cols = A[tier]["columns"]
    for j in idx[:60]:
        X = Service.features(raw.iloc[[j]], A[tier])
        num = [c for c in cols if c not in C.CAT]
        np.testing.assert_allclose(X[num].values.astype(float), F.loc[[j], num].values.astype(float), rtol=1e-6, atol=1e-6)

@pytest.mark.parametrize("tier", ["lite", "full"])
def test_predictions_match_known_materials(stuff, tier):
    raw, F, K, A, idx = stuff; diffs = []
    for j in idx:
        p = A[tier]["model"].predict(Service.features(raw.iloc[[j]], A[tier]))[0]; diffs.append(abs(p - K.loc[j, f"pred_{tier}_V"]))
    assert max(diffs) < 2e-3, f"max diff {max(diffs):.4f} V"

def _material(r, with_dft):
    n_fw = sum(eval(r["Framework Composition"]).values()); fd, fc = r["Working-Ion Fraction (Discharged)"], r["Working-Ion Fraction (Charged)"]
    m = dict(working_ion=r["Working Ion"], framework_composition=eval(r["Framework Composition"]), ion_per_fu_discharged=fd/(1-fd)*n_fw, ion_per_fu_charged=fc/(1-fc)*n_fw,
             space_group_number=int(r["space_group_number"]), crystal_system=r["crystal_system"], **{k: r[k] for k in C.LATTICE})
    if with_dft: m["dft"] = dict(computed_for_ion=r["Working Ion"], energy_above_hull_charged=r["Stability (Charged State)"], energy_above_hull_discharged=r["Stability (Discharged State)"],
                                 electrode_energy=r["Electrode_energy"], electrode_correction=r["Electrode_correction"], max_volume_change=r["Max Volume Change"])
    return m

def test_full_api_path_matches_known_materials(stuff):
    raw, F, K, A, idx = stuff; svc = Service(); worst = 0.0; n = 0
    for j in idx[:40]:
        for with_dft, tier in ((False, "lite"), (True, "full")):
            try: m = Material(**_material(raw.iloc[j], with_dft))
            except Exception: continue
            worst = max(worst, abs(svc.predict_one(m)["voltage_V"] - K.loc[j, f"pred_{tier}_V"])); n += 1
    assert n > 40 and worst < 5e-3, f"{n} checked, worst {worst:.4f} V"
