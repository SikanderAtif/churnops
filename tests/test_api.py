"""API tests against a tiny model trained on synthetic data (no AWS or DVC needed)."""
import json

import pytest
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient

from src.data.preprocess import add_features, build_spec, clean
from src.features import for_catboost, prepare_features
from tests.test_data import make_raw

CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5, "TotalCharges": 280.3,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    bundle = tmp_path_factory.mktemp("model")
    df = add_features(clean(make_raw(80), "Churn", "customerID"))
    spec = build_spec(df, "Churn")
    X, y = prepare_features(df, spec)
    model = CatBoostClassifier(iterations=20, verbose=0, allow_writing_files=False,
                               cat_features=spec["categorical_features"])
    model.fit(for_catboost(X, spec), y)
    model.save_model(str(bundle / "model.cbm"))
    (bundle / "feature_spec.json").write_text(json.dumps(spec))
    (bundle / "metadata.json").write_text(json.dumps({
        "framework": "catboost", "model_file": "model.cbm", "threshold": 0.5,
        "registered_model": "test-model", "registered_version": "1",
    }))

    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_DIR", str(bundle))
    from src.serving.app import app
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_returns_probability(client):
    r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["model_version"] == "test-model/v1"


def test_predict_accepts_blank_total_charges_for_new_customer(client):
    r = client.post("/predict", json={**CUSTOMER, "tenure": 0, "TotalCharges": None})
    assert r.status_code == 200


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [CUSTOMER, {**CUSTOMER, "Contract": "Two year"}]})
    assert r.status_code == 200 and r.json()["count"] == 2


@pytest.mark.parametrize("bad", [
    {**CUSTOMER, "Contract": "Five year"},      # unknown category
    {**CUSTOMER, "tenure": -1},                 # out of range
    {**CUSTOMER, "extra_field": 1},             # unexpected field
    {k: v for k, v in CUSTOMER.items() if k != "gender"},  # missing field
])
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_ui_and_docs_served(client):
    assert client.get("/").status_code == 200
    assert client.get("/docs").status_code == 200
