from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import joblib
import pandas as pd
import os

MODEL_PATH = "model/model.joblib"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Modèle introuvable à l'emplacement {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
MODEL_VERSION = "1.0" 

app = FastAPI(title="Churn Prediction API", version=MODEL_VERSION)

class ClientData(BaseModel):
    anciennete_mois: int = Field(..., ge=0, le=72)
    charges_mensuelles: float = Field(..., ge=50.0, le=551.43)
    data_go_mois: float = Field(..., ge=0.0, le=75.3)
    nb_appels_service_client: int = Field(..., ge=0, le=7)
    contrat: Literal['Annuel', 'Biennal', 'Mensuel']
    forfait: Literal['Postpaye', 'Prepaye', 'Pro']
    region: Literal['Centre', 'Nord', 'Oriental', 'Sud']

class PredictionResponse(BaseModel):
    probabilite: float
    classe: int
    version_modele: str

@app.get("/health")
def health_check():
    return {"status": "ok", "model_version": MODEL_VERSION}

@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientData):
    try:
        input_df = pd.DataFrame([client.model_dump()])
        proba = model.predict_proba(input_df)[0, 1]
        classe = int(model.predict(input_df)[0])
        return PredictionResponse(probabilite=float(proba), classe=classe, version_modele=MODEL_VERSION)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
