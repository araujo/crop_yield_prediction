import logging
import os
from dotenv import load_dotenv
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import BaggingRegressor

from data_engineer.data_loader import DataLoader
from data_engineer.data_handler import DataPreprocessor

logger = logging.getLogger(__name__)

load_dotenv(dotenv_path="config/.env")


class ModelTrainer:
    def __init__(self):
        self.model = BaggingRegressor(n_estimators=100, n_jobs=1)
        URI = f"{os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')}"
        logger.info(f"MLFLOW URI :{URI}")
        mlflow.set_tracking_uri(URI)

    def train_and_register(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        logger.info("Starting MLflow Run...")

        with mlflow.start_run(run_name=type(self.model).__name__) as run:
            try:
                logger.info("Starting fit...")
                self.model.fit(X_train, y_train)

                y_pred = self.model.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)

                logger.info("Logging metrics...")
                mlflow.log_params(self.model.get_params())
                mlflow.log_metrics({"MSE": mse, "MAE": mae, "R2": r2})

                logger.info("Logging the model...")
                mlflow.sklearn.log_model(self.model, artifact_path="model")

                logger.info(f"Model: {type(self.model).__name__} with R2: {r2}")
                model_uri = f"runs:/{run.info.run_id}/model"

                logger.info(f"Registering model at: {model_uri}")
                mlflow.register_model(model_uri, "CropYieldModel")
                logger.info(f"Model Registered at: {model_uri}")

            except Exception as e:
                logger.error(f"Error training model: {e}")
                raise


if __name__ == "__main__":
    DATA_FILE_PATH = "./data/yield_df.csv"
    TARGET_VARIABLE = "hg/ha_yield"

    data = DataLoader.load_full_data(DATA_FILE_PATH)

    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess(data)
    processed_data = preprocessor.categorize(processed_data)

    trainer = ModelTrainer()
    X, y = (
        processed_data.drop(labels=TARGET_VARIABLE, axis=1),
        processed_data[TARGET_VARIABLE],
    )
    trainer.train_and_register(X, y)
