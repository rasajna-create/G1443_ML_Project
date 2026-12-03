import json
from fastapi.testclient import TestClient
from api.main import app

gold = json.load(open("tests/golden.json"))
with TestClient(app) as c:
    for case in gold:
        case["voltage_V"] = c.post("/predict", json=case["input"]).json()["voltage_V"]
json.dump(gold, open("tests/golden.json", "w"), indent=1)
print("golden file updated")