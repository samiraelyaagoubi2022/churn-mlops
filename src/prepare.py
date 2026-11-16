import os
import pandas as pd
from src.pipeline import nettoyer

df = pd.read_csv("data/raw/clients.csv")
propre = nettoyer(df)
os.makedirs("data/prepared", exist_ok=True)
propre.to_csv("data/prepared/clients_propres.csv", index=False)
print(f"Préparation : {len(df)} -> {len(propre)} lignes")
