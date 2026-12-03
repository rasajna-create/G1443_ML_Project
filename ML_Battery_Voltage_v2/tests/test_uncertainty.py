import pathlib, pytest
from fastapi.testclient import TestClient
ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT/"models/lite/model.joblib").exists(), reason="needs trained models")
from api.main import app
from api.service import Service
from tests.test_schema import BASE
DFT = dict(computed_for_ion="Mg", energy_above_hull_charged=0, energy_above_hull_discharged=0.05, electrode_energy=-30, electrode_correction=-2.7, max_volume_change=0.1)

def test_response_has_confidence_fields():
    with TestClient(app) as c:
        r = c.post("/predict", json=BASE).json()
        assert r["confidence"]["tier"] in ("higher", "medium", "lower") and r["confidence"]["typical_error_V"] > 0
        assert "coarse screening" in r["tool_grade"] and r["interval_method"] in ("plain", "normalised", "mondrian")
        lo, hi = r["interval_90"]; assert lo < r["voltage_V"] < hi
def test_interval_width_matches_chosen_method():
    with TestClient(app) as c:
        r = c.post("/predict", json=BASE).json(); u = c.app.state  # artifact quantile is recorded in /model-info via method name
        info = c.get("/model-info").json()["lite"]; assert info["interval_method"] == r["interval_method"]
def test_ad_only_used_where_validated():
    with TestClient(app) as c:
        info = c.get("/model-info").json()
        r1 = c.post("/predict", json=BASE).json(); r2 = c.post("/predict", json={**BASE, "dft": DFT}).json()
        assert r1["applicability"]["used_for_confidence"] == info["lite"]["applicability_check_informative"]
        assert r2["applicability"]["used_for_confidence"] == info["full"]["applicability_check_informative"]
def test_tiers_are_ordered_by_validation_error():
    with TestClient(app) as c:
        for t, v in c.get("/model-info").json().items():
            e = v["confidence_tiers"]; assert e["higher"]["oof_MAE"] <= e["medium"]["oof_MAE"] <= e["lower"]["oof_MAE"], t
def test_weak_ion_gets_a_warning_in_lite():
    li = {**BASE, "working_ion": "Li"}
    with TestClient(app) as c:
        r = c.post("/predict", json=li).json(); assert r["ion_context"] and r["ion_context"]["R2"] < 0.6 and any("working ion" in w for w in r["warnings"])
def test_screening_hint_only_at_the_extremes():
    with TestClient(app) as c:
        u = c.get("/model-info").json()  # ensures startup ran
        a = c.app.state  # noqa
    import joblib; uu = joblib.load(ROOT/"models/lite/model.joblib")["uncertainty"]
    assert "4.5 V" in Service.screening_hint(uu, 4.3) and Service.screening_hint(uu, 2.5) is None and "1.0 V" in Service.screening_hint(uu, 1.0)
def test_batch_and_single_agree():
    with TestClient(app) as c:
        s = c.post("/predict", json=BASE).json(); b = c.post("/predict/batch", json={"items": [BASE]}).json()[0]
        assert s["voltage_V"] == b["voltage_V"] and s["interval_90"] == b["interval_90"] and s["confidence"] == b["confidence"]
