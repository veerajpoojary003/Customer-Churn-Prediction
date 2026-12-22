from imblearn.over_sampling import SMOTE

from src.utils.logger import logger


class SmoteHandler:

    def transform(self, X, y):

        logger.info("Applying SMOTE")

        smote = SMOTE(random_state=42)

        X_resampled, y_resampled = smote.fit_resample(X, y)

        logger.info("SMOTE Completed")

        return X_resampled, y_resampled