from sklearn.preprocessing import StandardScaler

from src.utils.logger import logger


class Scaler:

    def __init__(self):

        self.scaler = StandardScaler()

    def transform(self, df, numerical_columns):

        df[numerical_columns] = self.scaler.fit_transform(
            df[numerical_columns]
        )

        logger.info("Scaling Completed")

        return df