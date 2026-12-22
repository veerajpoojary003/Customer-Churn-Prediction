from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.utils.logger import logger


class Preprocessor:

    def __init__(self):

        self.preprocessor = None

    def fit_transform(self, train_df, target_column):

        logger.info("Preprocessing Started")

        X_train = train_df.drop(columns=[target_column])

        y_train = train_df[target_column]

        numerical_columns = X_train.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        categorical_columns = X_train.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        logger.info(f"Numerical Columns : {numerical_columns}")

        logger.info(f"Categorical Columns : {categorical_columns}")

        numerical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]
        )

        self.preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    numerical_pipeline,
                    numerical_columns
                ),
                (
                    "cat",
                    categorical_pipeline,
                    categorical_columns
                )
            ]
        )

        X_train = self.preprocessor.fit_transform(X_train)

        logger.info("Preprocessing Completed")

        return X_train, y_train

    def transform(self, test_df, target_column):

        X_test = test_df.drop(columns=[target_column])

        y_test = test_df[target_column]

        X_test = self.preprocessor.transform(X_test)

        return X_test, y_test

    def get_preprocessor(self):

        return self.preprocessor