import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from src.utils.constants import ROOT_DIR
from src.utils.logger import logger


class ModelEvaluator:

    def __init__(self):

        self.report_dir = ROOT_DIR / "reports"

        self.metrics_dir = self.report_dir / "metrics"

        self.images_dir = self.report_dir / "images"

        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.images_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(self, model, X_test, y_test, model_name):

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {

            "Accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),

            "Precision": round(
                precision_score(y_test, predictions), 4
            ),

            "Recall": round(
                recall_score(y_test, predictions), 4
            ),

            "F1 Score": round(
                f1_score(y_test, predictions), 4
            ),

            "ROC AUC": round(
                roc_auc_score(y_test, probabilities), 4
            )

        }

        self.save_confusion_matrix(
            y_test,
            predictions,
            model_name
        )

        self.save_roc_curve(
            model,
            X_test,
            y_test,
            model_name
        )

        return metrics

    def save_confusion_matrix(
        self,
        y_test,
        predictions,
        model_name
    ):

        plt.figure(figsize=(6,5))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions
        )

        plt.title(
            f"{model_name} Confusion Matrix"
        )

        plt.savefig(
            self.images_dir /
            f"{model_name}_confusion_matrix.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    def save_roc_curve(
        self,
        model,
        X_test,
        y_test,
        model_name
    ):

        plt.figure(figsize=(6,5))

        RocCurveDisplay.from_estimator(
            model,
            X_test,
            y_test
        )

        plt.title(
            f"{model_name} ROC Curve"
        )

        plt.savefig(
            self.images_dir /
            f"{model_name}_roc_curve.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    def save_results(self, results):

        with open(
            self.metrics_dir / "metrics.json",
            "w"
        ) as file:

            json.dump(
                results,
                file,
                indent=4
            )

        comparison = pd.DataFrame(results).T

        comparison.to_csv(
            self.metrics_dir /
            "model_comparison.csv"
        )

        logger.info(
            "Evaluation Reports Saved Successfully"
        )