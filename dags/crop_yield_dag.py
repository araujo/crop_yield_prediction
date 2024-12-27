import mlflow
import os
import logging
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
from data_engineer.data_loader import DataLoader
from data_engineer.data_handler import DataPreprocessor
from model_trainer.trainer import ModelTrainer
from model_trainer.retrainer import RetrainingPipeline
from datetime import timedelta

from dotenv import load_dotenv


logger = logging.getLogger(__name__)

load_dotenv(dotenv_path="config/.env")

DATA_FILE_PATH = os.path.join(
    os.getcwd(), "crop_yield_prediction", "data", "yield_df.csv"
)
TARGET_VARIABLE = "hg/ha_yield"

URI = f"{os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')}"
logger.info(f"FROM DAG MLFLOW URI:{URI}")
mlflow.set_tracking_uri(URI)


def train_model():
    logger.info("Model training Job started...")
    logger.info(f"Current Directory: {os.getcwd()}.")

    try:
        logger.info(f"Checking data file path: {DATA_FILE_PATH}")
        data = DataLoader.load_full_data(DATA_FILE_PATH)
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess(data)
        processed_data = preprocessor.categorize(processed_data)
        logger.info("Data Loaded...")

        trainer = ModelTrainer()
        X, y = (
            processed_data.drop(labels=TARGET_VARIABLE, axis=1),
            processed_data[TARGET_VARIABLE],
        )
        logger.info("Starting Training and Registering..")

        trainer.train_and_register(X, y)
        logger.info("Model Trained and Registered...")
    except Exception as e:
        logger.error(f"Failed Model Training Job: {e}")
        raise


def detect_and_retrain():
    logger.info("Detect and Retraining Job started...")
    try:
        baseline_data = DataLoader.load_full_data(DATA_FILE_PATH)
        live_data = DataLoader.load_partial_data(DATA_FILE_PATH, fraction=0.1)

        trainer = ModelTrainer()
        pipeline = RetrainingPipeline(trainer)
        pipeline.execute(baseline_data, live_data)
    except Exception as e:
        logger.error(f"Failed Detect and Retrain Job: {e}")
        raise


default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    "crop_yield_dag",
    default_args=default_args,
    schedule_interval="*/5 * * * *",
    start_date=datetime(2024, 12, 26),
    catchup=False,
    dagrun_timeout=timedelta(hours=2),
) as dag:
    train_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
        execution_timeout=timedelta(minutes=90),
    )

    detect_drift_task = PythonOperator(
        task_id="detect_and_retrain",
        python_callable=detect_and_retrain,
        execution_timeout=timedelta(minutes=90),
    )

    detect_drift_task >> train_task
