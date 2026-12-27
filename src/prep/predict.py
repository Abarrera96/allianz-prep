import logging
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline

from prep.data import load_policies

logger = logging.getLogger(__name__)


def predict(pipeline: Pipeline, policies: pd.DataFrame) -> pd.DataFrame:
    """Devuelve la probabilidad de siniestro de cada póliza."""
    return pd.DataFrame(
        {
            "policy_id": policies["policy_id"],
            "claim_probability": pipeline.predict_proba(policies)[:, 1],
        }
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    pipeline = joblib.load(config["model_path"])
    policies = load_policies(config["data_path"])
    predictions = predict(pipeline, policies)

    predictions.to_csv(config["predictions_path"], index=False)
    logger.info("Guardadas %d predicciones en %s", len(predictions), config["predictions_path"])
