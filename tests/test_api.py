from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "Spam Classifier API" in response.json()["message"]

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] == True

def test_predict_spam():
    response = client.post(
        "/predict",
        json={"text": "FREE MONEY!!! Click now to win $1000!"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "spam"
    assert "confidence" in data

def test_predict_ham():
    response = client.post(
        "/predict",
        json={"text": "Hey, can we meet for coffee tomorrow?"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "ham"
    assert "confidence" in data

def test_predict_batch():
    response = client.post(
        "/predict/batch",
        json={
            "emails": [
                "WIN FREE MONEY NOW!!!",
                "Meeting at 3 PM tomorrow",
                "Cheap meds online no prescription"
            ]
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3
    assert len(data["predictions"]) == 3

def test_predict_empty_text():
    response = client.post(
        "/predict",
        json={"text": ""}
    )
    assert response.status_code == 422  # Validation error

def test_batch_too_large():
    large_batch = ["test email"] * 101
    response = client.post(
        "/predict/batch",
        json={"emails": large_batch}
    )
    assert response.status_code == 400

def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "accuracy" in data
    assert "version" in data
    assert "model_type" in data