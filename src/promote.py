"""Promotion du meilleur modèle au registre MLflow."""
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.train import NOM_MODELE, TRACKING_URI

RACINE = Path(__file__).resolve().parent.parent


def promouvoir_meilleur():
    """Donne l'alias 'champion' à la version de meilleure AUC."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{NOM_MODELE}'")
    scores = []
    for v in versions:
        auc = client.get_run(v.run_id).data.metrics["auc"]
        scores.append((int(v.version), auc))
        print(f"version {v.version} : AUC = {auc:.4f}")
    meilleure, auc = max(scores, key=lambda t: t[1])
    client.set_registered_model_alias(NOM_MODELE, "champion", str(meilleure))
    print(f"champion -> version {meilleure} (AUC {auc:.4f})")
    return meilleure


def exporter_champion():
    """Sauvegarde le modèle champion dans model/model.joblib."""
    mlflow.set_tracking_uri(TRACKING_URI)
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")
    sortie = RACINE / "model" / "model.joblib"
    sortie.parent.mkdir(exist_ok=True)
    joblib.dump(modele, sortie)
    print("exporté :", sortie)


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
