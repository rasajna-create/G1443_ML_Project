import json, pathlib, pytest
from fastapi.testclient import TestClient
GOLD = pathlib.Path(__file__).parent / "golden.json"
pytestmark = pytest.mark.skipif(not (pathlib.Path(__file__).resolve().parents[1]/"models/lite/model.joblib").exists(), reason="train models first")
from api.main import app
from tests.test_schema import BASE
def client(): return TestClient(app)
def test_health_and_info():
    with client() as c:
        assert c.get("/health").json()["status"] == "ok"; assert "lite" in c.get("/model-info").json()
def test_predict_lite_has_calibrated_fields():
    with client() as c:
        r = c.post("/predict", json=BASE).json()
        assert r["model_used"] == "lite" and r["interval_90"][0] < r["voltage_V"] < r["interval_90"][1] and "model_version" in r
def test_invalid_input_422():
    with client() as c: assert c.post("/predict", json={**BASE, "space_group_number": 156.46}).status_code == 422
def test_dft_for_other_ion_falls_back_with_warning():
    dft = dict(computed_for_ion="Li", energy_above_hull_charged=0, energy_above_hull_discharged=0.05, electrode_energy=-30, electrode_correction=-2.7, max_volume_change=0.1)
    with client() as c:
        r = c.post("/predict", json={**BASE, "dft": dft}).json(); assert r["model_used"] == "lite" and any("DFT" in w for w in r["warnings"])
def test_full_model_routed():
    dft = dict(computed_for_ion="Mg", energy_above_hull_charged=0, energy_above_hull_discharged=0.05, electrode_energy=-30, electrode_correction=-2.7, max_volume_change=0.1)
    with client() as c: assert c.post("/predict", json={**BASE, "dft": dft}).json()["model_used"] == "full"
def test_golden_regression():
    if not GOLD.exists(): pytest.skip("no golden file")
    g = json.loads(GOLD.read_text())
    with client() as c:
        for case in g: assert abs(c.post("/predict", json=case["input"]).json()["voltage_V"] - case["voltage_V"]) < 1e-3
