import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "FastAPI ML Service is running"}

def test_predict_car():
    response = client.post("/predict/car", json={
        "make": "Toyota",
        "model_name": "Camry",
        "year": 2020,
        "style": "Sedan",
        "distance": 50000.0,
        "engine_capacity": 2.0
    })
    assert response.status_code == 200
    assert "prediction" in response.json()

def test_predict_power():
    response = client.post("/predict/power", json={
        "AT": 1.5,
        "R": 2.0,
        "W": 1200.0,
        "H": 1.8
    })
    assert response.status_code == 200
    assert "prediction" in response.json()

def test_get_predictions():
    response = client.get("/predictions")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
