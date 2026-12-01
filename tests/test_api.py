from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict_risk_client():
    payload = {
        "anciennete_mois": 6, "charges_mensuelles": 80.0, "data_go_mois": 10.0,
        "nb_appels_service_client": 5, "contrat": "Mensuel", "forfait": "Prepaye", "region": "Centre"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["probabilite"] <= 1
    assert data["classe"] == 1

def test_predict_unknown_contract():
    payload = {
        "anciennete_mois": 12, "charges_mensuelles": 100.0, "data_go_mois": 20.0,
        "nb_appels_service_client": 1, "contrat": "Inconnu", "forfait": "Prepaye", "region": "Centre"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
