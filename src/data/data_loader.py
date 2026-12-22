from pathlib import Path
import pandas as pd

from src.utils.constants import CONFIG_PATH, ROOT_DIR
from src.utils.helper import load_yaml
from src.utils.logger import logger
from src.utils.exception import CustomException


class DataLoader:
    """
    Loads the raw dataset from the configured location.
    """

    def __init__(self):

        # Load configuration
        self.config = load_yaml(CONFIG_PATH)

        # Build absolute path to dataset
        self.data_path = ROOT_DIR / self.config["paths"]["raw_data"]

    def load_data(self):

        try:

            logger.info("========== DATA LOADING STARTED ==========")

            logger.info(f"Dataset Path : {self.data_path}")

            if not self.data_path.exists():
                raise FileNotFoundError(
                    f"Dataset not found at:\n{self.data_path}"
                )

            df = pd.read_csv(self.data_path)

            logger.info("Dataset Loaded Successfully")

            logger.info(f"Shape : {df.shape}")

            logger.info("========== DATA LOADING COMPLETED ==========")

            return df

        except Exception as e:

            logger.error(str(e))

            raise CustomException(str(e))