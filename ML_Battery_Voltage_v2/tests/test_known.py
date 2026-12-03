import pathlib, pytest
from fastapi.testclient import TestClient
ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not ((ROOT/"data/known_materials.parquet").exists() and (ROOT/"models/lite/model.joblib").exists()), reason="needs precomputed data")
from api.main import app

def test_autocomplete_prefix_and_contains():
    with TestClient(app) as c:
        r = c.get("/known/formulas", params={"q": "fep"}).json()["formulas"]; assert r and all("fep" in f.lower() for f in r)
        assert c.get("/known/formulas", params={"q": "po4", "limit": 5}).json()["formulas"]
def test_autocomplete_validation():
    with TestClient(app) as c:
        assert c.get("/known/formulas", params={"q": ""}).status_code == 422
        assert c.get("/known/formulas", params={"q": "Fe", "limit": 500}).status_code == 422
def test_ions_and_rows_carry_split_and_spread():
    with TestClient(app) as c:
        f = c.get("/known/formulas", params={"q": "Mn"}).json()["formulas"][0]; ions = c.get("/known/ions", params={"formula": f}).json()["ions"]; assert ions
        rows = c.get("/known/materials", params={"formula": f, "ion": ions[0]}).json()["rows"]
        assert rows and {"split", "seen_in_training", "lite", "full"} <= set(rows[0]) and "spread_V" in rows[0]["full"]
        assert all((r["split"] == "train") == r["seen_in_training"] for r in rows)
def test_unknown_formula_404_and_bad_ion_422():
    with TestClient(app) as c:
        assert c.get("/known/ions", params={"formula": "Zz9"}).status_code == 404
        assert c.get("/known/materials", params={"formula": "FePO4", "ion": "Fe"}).status_code == 422
def test_stats_use_test_rows_only():
    with TestClient(app) as c:
        s = c.get("/known/stats").json(); assert s["n_test"] == 915 and s["lite"]["MAE"] > 0 and "held-out" in s["note"]
def test_cors_headers():
    with TestClient(app) as c:
        r = c.get("/health", headers={"Origin": "http://localhost:5173"}); assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "access-control-allow-origin" not in c.get("/health", headers={"Origin": "http://evil.example"}).headers
