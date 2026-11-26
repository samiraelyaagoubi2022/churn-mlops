"""Étape 5 : charger le modèle champion du registre et prédire le churn."""
import mlflow
import mlflow.sklearn
import pandas as pd

from src.train import COLS_CAT, COLS_NUM, DATA_PAR_DEFAUT, NOM_MODELE, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

# L'alias désigne « le champion du moment » : ce code ne change pas quand un meilleur modèle est promu
modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")

# 2 clients partis (churn = 1) et 1 client resté (churn = 0)
df_all = pd.read_csv(DATA_PAR_DEFAUT)
df = pd.concat([df_all[df_all["churn"] == 1].sample(2, random_state=7),
                df_all[df_all["churn"] == 0].sample(1, random_state=7)])

X = df[COLS_NUM + COLS_CAT].astype({c: "float64" for c in COLS_NUM})
proba = modele.predict_proba(X)[:, 1]

for (_, ligne), p in zip(df.iterrows(), proba):
    print(f"{ligne.get('client_id', '?')} : probabilité de churn = {p:.1%} "
          f"(churn réel : {ligne['churn']})")
