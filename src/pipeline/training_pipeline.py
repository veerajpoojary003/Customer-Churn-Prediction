from src.data.data_loader import DataLoader
from src.data.data_validation import DataValidation
from src.data.split_data import DataSplitter

from src.utils.logger import logger


class TrainingPipeline:

    def __init__(self):

        self.loader = DataLoader()
        self.validator = DataValidation()
        self.splitter = DataSplitter()

    def run(self):

        logger.info("=" * 60)
        logger.info("TRAINING PIPELINE STARTED")
        logger.info("=" * 60)

        # Load Dataset
        df = self.loader.load_data()

        # Validate Dataset
        self.validator.validate(df)

        # Split Dataset
        train_df, test_df = self.splitter.split(df)

        logger.info(f"Train Shape : {train_df.shape}")
        logger.info(f"Test Shape : {test_df.shape}")

        logger.info("=" * 60)
        logger.info("DATA INGESTION COMPLETED")
        logger.info("=" * 60)

        return train_df, test_df