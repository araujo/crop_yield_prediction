import os
from dotenv import load_dotenv
from fastapi.testclient import TestClient
import mlflow
from app.app import app
from data_engineer.data_loader import DataLoader
from data_engineer.data_handler import DataPreprocessor
from model_trainer.trainer import ModelTrainer

load_dotenv(dotenv_path="config/.env")

client = TestClient(app)

DATA_FILE_PATH = "./data/yield_df.csv"
TARGET_VARIABLE = "hg/ha_yield"

URI = f"{os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')}"
mlflow.set_tracking_uri(URI)


def test_full_pipeline():
    data = DataLoader.load_full_data(DATA_FILE_PATH)

    assert not data.empty

    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess(data)
    processed_data = preprocessor.categorize(processed_data)

    assert not processed_data.isnull().values.any()

    trainer = ModelTrainer()
    X, y = (
        processed_data.drop(labels=TARGET_VARIABLE, axis=1),
        processed_data[TARGET_VARIABLE],
    )
    trainer.train_and_register(X, y)

    test_features = X.iloc[:5].values.tolist()
    response = client.post(
        "/predict",
        json={
            "features": test_features,
            "model_name": "CropYieldModel",
            "model_version": "2",
        },
    )

    assert response.status_code == 200, f"API failed with status {response.status_code}"
    predictions = response.json().get("predictions", None)
    assert predictions is not None
    assert len(predictions) == 5


def test_predict_with_all_model_versions():
    data = DataLoader.load_full_data(DATA_FILE_PATH)
    assert not data.empty

    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess(data)
    processed_data = preprocessor.categorize(processed_data)
    assert not processed_data.isnull().values.any()

    X = processed_data.drop(labels=TARGET_VARIABLE, axis=1)
    test_features = X.iloc[:5].values.tolist()

    from mlflow.tracking import MlflowClient

    mlflow_client = MlflowClient()
    model_name = "CropYieldModel"
    registered_model = mlflow_client.get_registered_model(model_name)
    assert registered_model, f"Model '{model_name}' not found."

    model_versions = registered_model.latest_versions
    assert model_versions, f"No versions found for model '{model_name}'."

    response = client.post(
        "/predict", json={"features": test_features, "model_name": model_name}
    )
    assert response.status_code == 200
    predictions = response.json().get("predictions", None)
    assert predictions is not None
    assert len(predictions) == 5

    for version in model_versions:
        version_number = version.version
        response = client.post(
            "/predict",
            json={
                "features": test_features,
                "model_name": model_name,
                "model_version": version_number,
            },
        )
        assert response.status_code == 200, f"API failed for version {version_number}"
        predictions = response.json().get("predictions", None)
        assert (
            predictions is not None
        ), f"Predictions are None for version {version_number}"
        assert (
            len(predictions) == 5
        ), f"Unexpected prediction length for version {version_number}"
