import logging
from pathlib import Path

import joblib
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prep.data import load_policies
from prep.features import AgeTransformer

logger = logging.getLogger(__name__)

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


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    policies = load_policies(config["data_path"])
    logger.info("Leídas %d pólizas", len(policies))

    X_train, X_test, y_train, y_test = train_test_split(
        policies.drop(columns=config["target"]),
        policies[config["target"]],
        test_size=config["test_size"],
        random_state=config["random_state"],
        stratify=policies[config["target"]],
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    logger.info("AUC en test: %.3f", auc)

    model_path = Path(config["model_path"])
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, model_path)
    logger.info("Modelo guardado en %s", model_path)
