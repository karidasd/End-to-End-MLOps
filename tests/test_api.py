from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Churn Prediction API is running!"}

def test_predict_stay():
    """Test a customer that is highly likely to stay (long tenure, no support tickets)."""
    payload = {
        "age": 40,
        "tenure": 48,
        "monthly_charge": 50.0,
        "support_tickets": 0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["churn_prediction"] == 0
    assert data["churn_probability"] < 0.5
    assert "stay" in data["message"].lower()

def test_predict_churn():
    """Test a customer that is highly likely to churn (short tenure, high charge, many tickets)."""
    payload = {
        "age": 45,
        "tenure": 1,
        "monthly_charge": 120.0,
        "support_tickets": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["churn_prediction"] == 1
    assert data["churn_probability"] > 0.5
    assert "leave" in data["message"].lower()
