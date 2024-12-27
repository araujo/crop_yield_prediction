import logging
from data_engineer.data_loader import DataLoader
from monitor.model_monitor import DriftDetector
from model_trainer.trainer import ModelTrainer
from data_engineer.data_handler import DataPreprocessor
import pandas as pd

logger = logging.getLogger(__name__)

TARGET_VARIABLE = "hg/ha_yield"


class RetrainingPipeline:
    def __init__(self, trainer: ModelTrainer):
        self.trainer = trainer

    def execute(self, baseline_data, live_data):
        baseline_data = self.processed_data(baseline_data)
        live_data = self.processed_data(live_data)

        drift_detector = DriftDetector()
        logger.info("Executing Drift detection...")
        if drift_detector.detect_drift(baseline_data, live_data):
            logger.info("Data drift detected. Retraining the model...")
            X, y = self.contacted_data(baseline_data, live_data)
            self.trainer.train_and_register(X, y)

    def contacted_data(self, baseline_data, live_data):
        all_data = pd.concat([baseline_data, live_data]).reset_index(drop=True)

        X, y = (
            all_data.drop(labels=TARGET_VARIABLE, axis=1),
            all_data[TARGET_VARIABLE],
        )
        return X, y

    def processed_data(self, data):
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess(data)
        processed_data = preprocessor.categorize(processed_data)

        return processed_data


if __name__ == "__main__":
    DATA_FILE_PATH = "./data/yield_df.csv"
    TARGET_VARIABLE = "hg/ha_yield"
    baseline_data = DataLoader.load_full_data(DATA_FILE_PATH)
    live_data = DataLoader.load_partial_data(DATA_FILE_PATH, fraction=0.1)

    trainer = ModelTrainer()
    pipeline = RetrainingPipeline(trainer)
    pipeline.execute(baseline_data, live_data)
