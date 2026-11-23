"""Entraînement et suivi d'expériences avec MLflow."""
import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RACINE = Path(__file__).resolve().parent.parent
DATA_PAR_DEFAUT = RACINE / "data" / "clean" / "clients_propres.csv"
TRACKING_URI = f"sqlite:///{RACINE / 'mlflow.db'}"  # chemin absolu : marche aussi depuis Airflow
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"

CIBLE = "churn"
COLS_NUM = ["anciennete_mois", "charges_mensuelles", "data_go_mois",
            "nb_appels_service_client"]
COLS_CAT = ["contrat", "forfait", "region"]


def entrainer(data, model="logreg", C=1.0, n_estimators=200, max_depth=None):
    """Entraîne un modèle, trace le run dans MLflow et l'inscrit au registre."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIENCE)

    df = pd.read_csv(data)
    # entiers -> float64 : évite les soucis de signature si une valeur manque un jour
    X = df[COLS_NUM + COLS_CAT].astype({c: "float64" for c in COLS_NUM})
    y = df[CIBLE]

    prep = ColumnTransformer([
        ("num", StandardScaler(), COLS_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLS_CAT),
    ])

    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
        params = {"model": "logreg", "C": C}
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=42, n_jobs=-1,
        )
        params = {"model": "rf", "n_estimators": n_estimators,
                  "max_depth": max_depth}
    else:
        raise ValueError(f"modèle inconnu : {model}")

    pipe = Pipeline([("prep", prep), ("clf", clf)])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    with mlflow.start_run() as run:
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)

        mlflow.log_params({**params, "test_size": 0.2, "seed": 42})
        mlflow.log_metric("auc", roc_auc_score(y_te, proba))
        mlflow.log_metric("f1", f1_score(y_te, pred))
        mlflow.log_metric("accuracy", accuracy_score(y_te, pred))

        signature = infer_signature(X_te, pipe.predict(X_te))
        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=signature,
            registered_model_name=NOM_MODELE,
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        return run.info.run_id


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA_PAR_DEFAUT))
    p.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=None)
    a = p.parse_args()
    print("run_id :", entrainer(a.data, a.model, a.C, a.n_estimators, a.max_depth))
