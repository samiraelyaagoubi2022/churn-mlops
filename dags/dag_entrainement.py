"""TP5 : entraînement parallèle de 4 modèles, promotion et export du champion."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import pendulum
from airflow.sdk import dag, task

from src.promote import exporter_champion, promouvoir_meilleur
from src.train import DATA_PAR_DEFAUT, entrainer

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,                      # déclenché à la main
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["mlops", "tp5"],
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> str:
        chemin = Path(DATA_PAR_DEFAUT)
        if not chemin.exists():
            raise FileNotFoundError(f"Données introuvables : {chemin}")
        df = pd.read_csv(chemin)
        if len(df) < 1000 or "churn" not in df.columns:
            raise ValueError("Jeu de données invalide (trop petit ou sans colonne churn)")
        taux = df["churn"].mean()
        if not 0.05 <= taux <= 0.60:
            raise ValueError(f"Taux de churn invraisemblable : {taux:.3f}")
        print(f"Données OK : {len(df)} lignes, churn = {taux:.3f}")
        return str(chemin)

    @task
    def entrainer_modele(chemin: str, config: dict) -> str:
        run_id = entrainer(chemin, **config)
        print(f"Run {run_id} terminé pour {config}")
        return run_id

    @task
    def promouvoir(run_ids: list[str]) -> int:
        print(f"{len(list(run_ids))} entraînements terminés")
        return int(promouvoir_meilleur())

    @task
    def exporter(version: int) -> str:
        exporter_champion()
        return f"champion = version {version}"

    chemin = verifier_donnees()
    runs = entrainer_modele.partial(chemin=chemin).expand(config=CONFIGS)
    exporter(promouvoir(runs))


mlops_entrainement()
