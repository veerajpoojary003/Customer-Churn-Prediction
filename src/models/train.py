from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

from src.models.evaluate import ModelEvaluator
from src.utils.logger import logger


class ModelTrainer:

    def __init__(self):

        self.models = {

            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                random_state=42
            ),

            "XGBoost": XGBClassifier(
                random_state=42,
                eval_metric="logloss"
            )

        }

        self.evaluator = ModelEvaluator()

    def tune_random_forest(self):

        params = {

            "n_estimators": [100, 200, 300],

            "max_depth": [5, 10, 20, None],

            "min_samples_split": [2, 5, 10],

            "min_samples_leaf": [1, 2, 4]

        }

        return RandomizedSearchCV(

            estimator=RandomForestClassifier(
                random_state=42
            ),

            param_distributions=params,

            n_iter=10,

            cv=5,

            scoring="roc_auc",

            random_state=42,

            n_jobs=-1

        )

    def tune_xgboost(self):

        params = {

            "n_estimators": [100, 200, 300],

            "max_depth": [3, 5, 7],

            "learning_rate": [0.01, 0.05, 0.1],

            "subsample": [0.8, 1.0],

            "colsample_bytree": [0.8, 1.0]

        }

        return RandomizedSearchCV(

            estimator=XGBClassifier(
                random_state=42,
                eval_metric="logloss"
            ),

            param_distributions=params,

            n_iter=10,

            cv=5,

            scoring="roc_auc",

            random_state=42,

            n_jobs=-1

        )

    def train_models(
        self,
        X_train,
        y_train,
        X_test,
        y_test
    ):

        logger.info("Training Models")

        results = {}

        best_model = None

        best_score = 0

        for name, model in self.models.items():

            print("\n" + "=" * 60)
            print(f"Training {name}")

            # -------------------------
            # Hyperparameter Tuning
            # -------------------------

            if name == "Random Forest":

                model = self.tune_random_forest()

            elif name == "XGBoost":

                model = self.tune_xgboost()

            # -------------------------
            # Train Model
            # -------------------------

            model.fit(
                X_train,
                y_train
            )

            # -------------------------
            # Get Best Estimator
            # -------------------------

            if hasattr(model, "best_estimator_"):

                print("\nBest Parameters")

                print(model.best_params_)

                print("\nBest CV ROC-AUC")

                print(model.best_score_)

                trained_model = model.best_estimator_

            else:

                trained_model = model

            # -------------------------
            # Debug Information
            # -------------------------

            print("\nModel Type")

            print(type(trained_model))

            predictions = trained_model.predict(X_test)

            print("\nFirst 20 Predictions")

            print(predictions[:20])

            # -------------------------
            # Evaluate
            # -------------------------

            metrics = self.evaluator.evaluate(

                trained_model,

                X_test,

                y_test,

                name

            )

            results[name] = metrics

            if metrics["ROC AUC"] > best_score:

                best_score = metrics["ROC AUC"]

                best_model = trained_model

        self.evaluator.save_results(results)

        return best_model, results