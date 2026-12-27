from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prep.features import AgeTransformer

NUMERIC = ["driver_age", "car_age"]
CATEGORICAL = ["region", "fuel"]


def build_pipeline() -> Pipeline:
    """Une las variables y el modelo en una sola pieza."""
    columns = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline(
        [
            ("ages", AgeTransformer()),
            ("columns", columns),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )