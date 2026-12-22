from src.utils.logger import logger
from src.utils.helper import load_yaml
from src.utils.constants import CONFIG_PATH
from src.utils.exception import CustomException


class DataValidation:

    def __init__(self):

        self.config = load_yaml(CONFIG_PATH)

        self.target = self.config["dataset"]["target_column"]

    def validate(self, df):

        try:

            logger.info("Validating Dataset...")

            if df.empty:
                raise ValueError("Dataset is Empty")

            if self.target not in df.columns:
                raise ValueError(
                    f"Target Column '{self.target}' not found."
                )

            duplicate_rows = df.duplicated().sum()

            logger.info(
                f"Duplicate Rows : {duplicate_rows}"
            )

            logger.info(
                f"Missing Values : {df.isnull().sum().sum()}"
            )

            logger.info("Validation Completed")

            return True

        except Exception as e:

            logger.error(str(e))

            raise CustomException(str(e))