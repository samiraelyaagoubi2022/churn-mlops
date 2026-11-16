import pandas as pd
import pandera.pandas as pa
from src.schema import schema

df = pd.read_csv("data/raw/clients.csv")
try:
    schema.validate(df, lazy=True)
    print("Données valides")
except pa.errors.SchemaErrors as e:
    print(e.failure_cases[["column", "check", "failure_case"]].drop_duplicates("check"))
