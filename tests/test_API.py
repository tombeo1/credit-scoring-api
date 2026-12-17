from fastapi.testclient import TestClient

from app.main import app

VALID = {
    "revolving_utilization": 0.3,
    "age": 35,
    "past_due_30_59": 0,
    "debt_ratio": 0.3,
    "monthly_income": 6000,
    "open_credit_lines": 8,
    "times_90_days_late": 0,
    "real_estate_loans": 1,
    "past_due_60_89": 0,
    "dependents": 1,
}

RISKY = {
    "revolving_utilization": 1.2,
    "age": 25,
    "past_due_30_59": 3,
    "debt_ratio": 0.9,
    "monthly_income": 2000,
    "open_credit_lines": 8,
    "times_90_days_late": 2,
    "real_estate_loans": 0,
    "past_due_60_89": 2,
    "dependents": 2,
}


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_predict_returns_probability():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID)
        assert r.status_code == 200
        p = r.json()["probability_of_default"]
        assert 0 <= p <= 1


def test_predict_rejects_underage():
    with TestClient(app) as client:
        r = client.post("/predict", json={**VALID, "age": 10})
        assert r.status_code == 422


def test_predict_works_without_optional_fields():
    payload = {k: v for k, v in VALID.items() if k not in ("monthly_income", "dependents")}
    with TestClient(app) as client:
        r = client.post("/predict", json=payload)
        assert r.status_code == 200


def test_risky_customer_scores_higher_than_safe_customer():
    with TestClient(app) as client:
        safe = client.post("/predict", json=VALID).json()["probability_of_default"]
        risky = client.post("/predict", json=RISKY).json()["probability_of_default"]
        assert risky > safedocker --version