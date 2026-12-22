from sklearn.preprocessing import LabelEncoder

from src.pipeline.training_pipeline import TrainingPipeline
from src.features.feature_engineering import FeatureEngineer
from src.preprocessing.preprocessing_pipeline import Preprocessor
from src.features.smote import SmoteHandler
from src.models.train import ModelTrainer
from src.models.save_model import ModelSaver

TARGET = "Churn"


def main():

    # =====================================
    # Data Ingestion
    # =====================================
    pipeline = TrainingPipeline()

    train_df, test_df = pipeline.run()

    # =====================================
    # Feature Engineering
    # =====================================
    feature_engineer = FeatureEngineer()

    train_df = feature_engineer.transform(train_df)
    test_df = feature_engineer.transform(test_df)

    # =====================================
    # Encode Target Variable
    # =====================================
    label_encoder = LabelEncoder()

    train_df[TARGET] = label_encoder.fit_transform(train_df[TARGET])
    test_df[TARGET] = label_encoder.transform(test_df[TARGET])

    # =====================================
    # Preprocessing
    # =====================================
    preprocessor = Preprocessor()

    X_train, y_train = preprocessor.fit_transform(
        train_df,
        TARGET
    )

    X_test, y_test = preprocessor.transform(
        test_df,
        TARGET
    )

    # =====================================
    # Apply SMOTE (Training Data Only)
    # =====================================
    smote = SmoteHandler()

    X_train, y_train = smote.transform(
        X_train,
        y_train
    )

    # =====================================
    # Train Models
    # =====================================
    trainer = ModelTrainer()

    best_model, results = trainer.train_models(
        X_train,
        y_train,
        X_test,
        y_test
    )

    # =====================================
    # Save Best Model & Preprocessor
    # =====================================
    saver = ModelSaver()

    saver.save_model(
        best_model,
        preprocessor.get_preprocessor()
    )

    # =====================================
    # Display Results
    # =====================================
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    for model_name, metrics in results.items():

        print(f"\n{model_name}")

        print("-" * 40)

        for metric, value in metrics.items():
            print(f"{metric:<20}: {value}")

    print("\n" + "=" * 70)
    print("Training Completed Successfully")
    print("=" * 70)


if __name__ == "__main__":
    main()