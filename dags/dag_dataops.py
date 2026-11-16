from datetime import datetime

from airflow.sdk import dag, task

RAW = "data/raw/clients.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2},
    tags=["tp4", "dataops"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        import os
        import pandas as pd

        chemin = os.path.abspath(RAW)
        df = pd.read_csv(chemin)
        print(f"Extraction : {len(df)} lignes depuis {chemin}")
        return chemin

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        import os
        import pandas as pd
        from src.pipeline import nettoyer

        df = pd.read_csv(chemin_brut)
        propre = nettoyer(df)
        sortie = os.path.abspath("data/staging/clients_propres.csv")
        os.makedirs(os.path.dirname(sortie), exist_ok=True)
        propre.to_csv(sortie, index=False)
        print(f"Nettoyage : {len(df)} -> {len(propre)} lignes")
        return sortie

    @task
    def valider_donnees(chemin_propre: str) -> str:
        import pandas as pd
        from src.schema import schema

        df = pd.read_csv(chemin_propre)
        schema.validate(df, lazy=True)   # lève SchemaErrors si le contrat est violé
        print(f"Validation OK : {len(df)} lignes conformes au contrat")
        return chemin_propre

    @task
    def publier(chemin_valide: str) -> str:
        import os
        import shutil

        sortie = os.path.abspath("data/clean/clients_propres.csv")
        os.makedirs(os.path.dirname(sortie), exist_ok=True)
        shutil.copy(chemin_valide, sortie)
        print(f"Publié : {sortie}")
        return sortie

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
