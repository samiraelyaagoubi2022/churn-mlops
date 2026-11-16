import pandas as pd
import pandera.pandas as pa
import pytest

from src.pipeline import nettoyer
from src.schema import schema


@pytest.fixture
def brut():
    return pd.read_csv("data/raw/clients.csv")


def test_brut_viole_le_contrat(brut):
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(brut, lazy=True)


def test_propre_respecte_le_contrat(brut):
    schema.validate(nettoyer(brut), lazy=True)


def test_taux_churn_plausible(brut):
    taux = nettoyer(brut)["churn"].mean()
    assert 0.10 <= taux <= 0.60
