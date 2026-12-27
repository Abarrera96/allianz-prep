from pathlib import Path

import pandas as pd

DATE_COLUMNS = ["start_date", "birth_date", "car_registration_date"]


def load_policies(path: str | Path) -> pd.DataFrame:
    """Lee las pólizas de un CSV y convierte las fechas."""
    return pd.read_csv(path, parse_dates=DATE_COLUMNS)
