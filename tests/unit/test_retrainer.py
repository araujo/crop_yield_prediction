import unittest
from unittest.mock import Mock, patch
import pandas as pd

from model_trainer.retrainer import RetrainingPipeline


TARGET_VARIABLE = "hg/ha_yield"


class TestRetrainingPipeline(unittest.TestCase):
    def setUp(self):
        # Mock ModelTrainer
        self.mock_trainer = Mock()

        # Create a RetrainingPipeline instance with the mocked trainer
        self.pipeline = RetrainingPipeline(trainer=self.mock_trainer)

    @patch("monitor.model_monitor.DriftDetector")
    @patch("data_engineer.data_handler.DataPreprocessor")
    def test_execute_no_drift_detected(self, MockDataPreprocessor, MockDriftDetector):
        # Mock data without "Unnamed: 0"
        baseline_data = pd.DataFrame(
            {"feature1": [1, 2], "feature2": [3, 4], TARGET_VARIABLE: [0, 1]}
        )
        live_data = pd.DataFrame(
            {"feature1": [5, 6], "feature2": [7, 8], TARGET_VARIABLE: [1, 0]}
        )

        # Mock DataPreprocessor behavior
        mock_preprocessor = MockDataPreprocessor.return_value
        mock_preprocessor.preprocess.side_effect = lambda data: data
        mock_preprocessor.categorize.side_effect = lambda data: data

        # Mock DriftDetector behavior
        mock_drift_detector = MockDriftDetector.return_value
        mock_drift_detector.detect_drift.return_value = False

        # Call execute
        self.pipeline.execute(baseline_data, live_data)

        # Assert that no training occurs when no drift is detected
        self.mock_trainer.train_and_register.assert_not_called()

    @patch(
        "model_trainer.retrainer.DriftDetector"
    )  # Update path to match actual import
    @patch("data_engineer.data_handler.DataPreprocessor")
    def test_execute_with_drift_detected(self, MockDataPreprocessor, MockDriftDetector):
        # Mock data
        baseline_data = pd.DataFrame(
            {"feature1": [1, 2], "feature2": [3, 4], TARGET_VARIABLE: [0, 1]}
        )
        live_data = pd.DataFrame(
            {"feature1": [5, 6], "feature2": [7, 8], TARGET_VARIABLE: [1, 0]}
        )

        # Mock DataPreprocessor behavior
        mock_preprocessor = MockDataPreprocessor.return_value
        mock_preprocessor.preprocess.side_effect = lambda data: data
        mock_preprocessor.categorize.side_effect = lambda data: data

        # Mock DriftDetector behavior
        mock_drift_detector = MockDriftDetector.return_value
        mock_drift_detector.detect_drift.return_value = True

        # Debugging: Ensure the mock is set up correctly
        print(
            f"Mock detect_drift return value: {mock_drift_detector.detect_drift.return_value}"
        )

        # Call execute
        self.pipeline.execute(baseline_data, live_data)

        # Assert that training occurs when drift is detected
        self.mock_trainer.train_and_register.assert_called_once()

    @patch("model_trainer.retrainer.DataPreprocessor")  # Ensure correct path
    def test_processed_data(self, MockDataPreprocessor):
        # Mock data
        data = pd.DataFrame({"feature1": [1, 2], "feature2": [3, 4]})

        # Mock DataPreprocessor behavior
        mock_preprocessor = MockDataPreprocessor.return_value
        mock_preprocessor.preprocess.side_effect = lambda df: df
        mock_preprocessor.categorize.side_effect = lambda df: df

        # Call processed_data
        result = self.pipeline.processed_data(data)

        # Debugging: Verify that preprocess and categorize are called
        print(f"Mock preprocess call count: {mock_preprocessor.preprocess.call_count}")
        print(f"Mock categorize call count: {mock_preprocessor.categorize.call_count}")

        # Assert the data is preprocessed and categorized
        mock_preprocessor.preprocess.assert_called_once_with(data)
        mock_preprocessor.categorize.assert_called_once_with(data)
        self.assertTrue(result.equals(data))

    def test_contacted_data(self):
        # Mock data
        baseline_data = pd.DataFrame(
            {
                "feature1": [1, 2],
                "feature2": [3, 4],
                TARGET_VARIABLE: [0, 1],
            }
        )
        live_data = pd.DataFrame(
            {
                "feature1": [5, 6],
                "feature2": [7, 8],
                TARGET_VARIABLE: [1, 0],
            }
        )

        # Expected result
        expected_X = pd.DataFrame(
            {
                "feature1": [1, 2, 5, 6],
                "feature2": [3, 4, 7, 8],
            }
        )
        expected_y = pd.Series([0, 1, 1, 0], name=TARGET_VARIABLE)

        # Call contacted_data
        X, y = self.pipeline.contacted_data(baseline_data, live_data)

        # Assert results
        pd.testing.assert_frame_equal(X, expected_X)
        pd.testing.assert_series_equal(y, expected_y)
