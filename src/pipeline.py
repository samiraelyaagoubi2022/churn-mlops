import numpy as np
import pandas as pd

COLS_NUM = ["charges_mensuelles", "data_go_mois"]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Fonction pure : ne modifie pas df, retourne un nouveau DataFrame."""
    df = df.drop_duplicates(subset="client_id").copy()
    df.loc[df["data_go_mois"] < 0, "data_go_mois"] = np.nan
    for col in COLS_NUM:
        df[col] = df[col].fillna(df[col].median())
    return df.reset_index(drop=True)
