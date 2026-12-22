import numpy as np
import pandas as pd

from src.utils.logger import logger
from src.utils.exception import CustomException


class FeatureEngineer:

    def transform(self, df):

        try:

            logger.info("Feature Engineering Started")

            # ----------------------------
            # Drop customerID
            # ----------------------------

            if "customerID" in df.columns:
                df = df.drop(columns=["customerID"])

            # ----------------------------
            # Convert TotalCharges
            # ----------------------------

            df["TotalCharges"] = (
                df["TotalCharges"]
                .replace(" ", np.nan)
                .astype(float)
            )

            df["TotalCharges"] = (
                df["TotalCharges"]
                .fillna(df["TotalCharges"].median())
            )

            # ----------------------------
            # Tenure Group
            # ----------------------------

            df["TenureGroup"] = pd.cut(
                df["tenure"],
                bins=[0,12,24,48,72],
                labels=[
                    "0-12",
                    "13-24",
                    "25-48",
                    "48+"
                ]
            )

            # ----------------------------
            # Has Family
            # ----------------------------

            df["HasFamily"] = np.where(

                (df["Partner"]=="Yes")
                |
                (df["Dependents"]=="Yes"),

                "Yes",

                "No"

            )

            # ----------------------------
            # Total Services
            # ----------------------------

            service_columns = [

                "PhoneService",

                "OnlineSecurity",

                "OnlineBackup",

                "DeviceProtection",

                "TechSupport",

                "StreamingTV",

                "StreamingMovies"

            ]

            df["TotalServices"] = (

                df[service_columns]

                .eq("Yes")

                .sum(axis=1)

            )

            # ----------------------------
            # Monthly Charge Category
            # ----------------------------

            df["ChargeCategory"] = pd.cut(

                df["MonthlyCharges"],

                bins=[0,35,70,120],

                labels=[

                    "Low",

                    "Medium",

                    "High"

                ]

            )

            logger.info("Feature Engineering Completed")

            return df

        except Exception as e:

            raise CustomException(str(e))