import pandas as pd
import joblib

from src.utils.constants import ROOT_DIR
from src.features.feature_engineering import FeatureEngineer


class PredictionService:

    def __init__(self):

        self.model = joblib.load(
            ROOT_DIR / "models" / "best_model.pkl"
        )

        self.preprocessor = joblib.load(
            ROOT_DIR / "models" / "preprocessor.pkl"
        )

        self.feature_engineer = FeatureEngineer()

    def predict(self, customer):

        df = pd.DataFrame([customer])

        df = self.feature_engineer.transform(df)

        transformed = self.preprocessor.transform(df)

        prediction = self.model.predict(transformed)[0]

        probability = self.model.predict_proba(transformed)[0][1]

        return prediction, probability