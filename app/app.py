import logging
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import mlflow.pyfunc

from data_engineer.data_handler import DataPreprocessor
from data_engineer.data_loader import DataLoader
from model_trainer.trainer import ModelTrainer

load_dotenv(dotenv_path="config/.env")
logger = logging.getLogger(__name__)

app = FastAPI()


class PredictionRequest(BaseModel):
    features: List[List[float]]
    model_name: str
    model_version: Optional[str] = "latest"


@app.get("/train")
async def train_model():
    try:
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

    except Exception as e:
        logger.error(f"Error training model: {e}")
        raise e


@app.post("/predict")
async def predict(request: PredictionRequest):
    try:
        URI = f"{os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')}"
        logger.info(f"FRom APP, MLFLOW_TRACKING_URI:{URI}")
        mlflow.set_tracking_uri(URI)

        model_uri = f"models:/{request.model_name}/{request.model_version}"
        logger.info(f"Loading the model from mlflow registry:{model_uri}")
        model = mlflow.pyfunc.load_model(model_uri)
        predictions = model.predict(request.features)
        return {"predictions": predictions.tolist()}

    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        raise e


@app.get("/")
async def root():
    return {"message": "Crop Yield Prediction API is running."}
