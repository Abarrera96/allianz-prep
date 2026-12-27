import pandas as pd
import pytest


@pytest.fixture
def policies() -> pd.DataFrame:
    """Cuatro pólizas pequeñas con edades conocidas."""
    return pd.DataFrame(
        {
            "policy_id": [1, 2, 3, 4],
            "start_date": pd.to_datetime(["2025-06-01"] * 4),
            "birth_date": pd.to_datetime(["2005-01-01", "1985-01-01", "1970-01-01", "2003-01-01"]),
            "car_registration_date": pd.to_datetime(
                ["2015-01-01", "2020-01-01", "2023-01-01", "2010-01-01"]
            ),
            "region": ["Madrid", "Sevilla", "Valencia", "Madrid"],
            "fuel": ["diesel", "gasolina", "electrico", "diesel"],
            "claim": [1, 0, 0, 1],
        }
    )
