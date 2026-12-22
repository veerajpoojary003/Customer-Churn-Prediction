from pathlib import Path

from sklearn.model_selection import train_test_split

from src.utils.helper import load_yaml
from src.utils.constants import CONFIG_PATH
from src.utils.logger import logger
from src.utils.exception import CustomException


class DataSplitter:

    def __init__(self):

        config = load_yaml(CONFIG_PATH)

        self.test_size = config["split"]["test_size"]

        self.random_state = config["split"]["random_state"]

        self.target = config["dataset"]["target_column"]

        self.save_path = Path(
            config["paths"]["processed_data"]
        )

    def split(self, df):

        try:

            logger.info("Splitting Dataset")

            train_df, test_df = train_test_split(
                df,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=df[self.target]
            )

            self.save_path.mkdir(
                parents=True,
                exist_ok=True
            )

            train_df.to_csv(
                self.save_path / "train.csv",
                index=False
            )

            test_df.to_csv(
                self.save_path / "test.csv",
                index=False
            )

            logger.info(
                "Train Test Split Completed Successfully"
            )

            return train_df, test_df

        except Exception as e:

            logger.error(str(e))

            raise CustomException(str(e))