import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check

schema = DataFrameSchema(
    {
        "client_id": Column(str, unique=True, nullable=False),
        "anciennete_mois": Column(int, Check.ge(0), nullable=False),
        "contrat": Column(str, Check.isin(["Mensuel", "Annuel", "Biennal"])),
        "forfait": Column(str, Check.isin(["Prepaye", "Postpaye", "Pro"])),
        "region": Column(str, Check.isin(["Nord", "Centre", "Sud", "Oriental"])),
        "charges_mensuelles": Column(float, Check.gt(0), nullable=False),
        "data_go_mois": Column(float, Check.ge(0), nullable=False),
        "nb_appels_service_client": Column(int, Check.ge(0), nullable=False),
        "churn": Column(int, Check.isin([0, 1]), nullable=False),
    },
    strict=True,   # aucune colonne en trop
)
