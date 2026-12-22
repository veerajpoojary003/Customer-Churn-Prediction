import joblib
from pathlib import Path

from src.utils.constants import ROOT_DIR
from src.utils.logger import logger


class ModelSaver:

    def __init__(self):

        self.model_dir = ROOT_DIR / "models"

        self.model_dir.mkdir(
            exist_ok=True
        )

    def save_model(
        self,
        model,
        preprocessor,
        filename="best_model.pkl"
    ):

        logger.info("Saving Model")

        joblib.dump(
            model,
            self.model_dir / filename
        )

        joblib.dump(
            preprocessor,
            self.model_dir / "preprocessor.pkl"
        )

        logger.info("Model Saved Successfully")