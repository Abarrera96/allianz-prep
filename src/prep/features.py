import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DAYS_PER_YEAR = 365.25


class AgeTransformer(TransformerMixin, BaseEstimator):
    """Calcula la edad del conductor y del coche al inicio de la póliza."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "AgeTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["driver_age"] = (X["start_date"] - X["birth_date"]).dt.days // DAYS_PER_YEAR
        X["car_age"] = (X["start_date"] - X["car_registration_date"]).dt.days // DAYS_PER_YEAR
        return X
