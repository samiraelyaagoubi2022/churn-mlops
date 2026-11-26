from __future__ import annotations
import pendulum
import pandas as pd
from airflow.decorators import dag, task
from src.pipeline import nettoyer
from src.schema import schema

RAW_PATH = "data/raw/clients.csv"
CHURN_MIN, CHURN_MAX = 0.10, 0.60

@dag(dag_id="dag_entrainement_churn", schedule="@daily",
     start_date=pendulum.datetime(2026, 11, 1, tz="UTC"), catchup=False,
     tags=["churn", "mlops", "tp4"])
def dag_entrainement_churn():

    @task
    def extraire() -> str:
        df = pd.read_csv(RAW_PATH)
        print(f"Lignes lues : {len(df)}")
        return RAW_PATH

    @task
    def nettoyer_task(path: str) -> str:
        df = nettoyer(pd.read_csv(path))
        out = "data/processed/clients_clean.csv"
        import os; os.makedirs("data/processed", exist_ok=True)
        df.to_csv(out, index=False)
        return out          # on passe un chemin, pas un DataFrame (XCom léger)

    @task
    def valider(path: str) -> str:
        df = pd.read_csv(path)
        schema.validate(df, lazy=True)
        taux = df["churn"].mean()
        if not (CHURN_MIN <= taux <= CHURN_MAX):
            raise ValueError(f"Churn invraisemblable : {taux:.3f}")
        print(f"Lot validé : {len(df)} lignes, churn={taux:.3f}")
        return path

    @task
    def entrainer(path: str) -> str:
        print(f"Entraînement sur {path}")
        return "churn-model"

    @task
    def promouvoir_task(model_name: str) -> None:
        print(f"Promotion du champion : {model_name}")

    promouvoir_task(entrainer(valider(nettoyer_task(extraire()))))

dag_entrainement_churn()
