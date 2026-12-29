from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

patient = {
    "Age": 54, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
    "Cholesterol": 239, "FastingBS": 0, "RestingECG": "Normal",
    "MaxHR": 140, "ExerciseAngina": "Y", "Oldpeak": 1.5, "ST_Slope": "Flat",
}


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "running"}


def test_predict():
    response = client.post("/predict", json=patient)
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1


def test_invalid_age():
    response = client.post("/predict", json={**patient, "Age": -5})
    assert response.status_code == 422