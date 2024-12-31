from unittest.mock import Mock, patch
import pandas as pd
from model_trainer.retrainer import RetrainingPipeline

TARGET_VARIABLE = "hg/ha_yield"


mock_trainer = Mock()

pipeline = RetrainingPipeline(trainer=mock_trainer)


@patch("monitor.model_monitor.DriftDetector")
@patch("data_engineer.data_handler.DataPreprocessor")
def test_execute_no_drift_detected(MockDataPreprocessor, MockDriftDetector):
    baseline_data = pd.DataFrame(
        {"feature1": [1, 2], "feature2": [3, 4], TARGET_VARIABLE: [0, 1]}
    )
    live_data = pd.DataFrame(
        {"feature1": [5, 6], "feature2": [7, 8], TARGET_VARIABLE: [1, 0]}
    )

    mock_preprocessor = MockDataPreprocessor.return_value
    mock_preprocessor.preprocess.side_effect = lambda data: data
    mock_preprocessor.categorize.side_effect = lambda data: data

    mock_drift_detector = MockDriftDetector.return_value
    mock_drift_detector.detect_drift.return_value = False

    pipeline.execute(baseline_data, live_data)

    mock_trainer.train_and_register.assert_not_called()


@patch("model_trainer.retrainer.DriftDetector")
@patch("data_engineer.data_handler.DataPreprocessor")
def test_execute_with_drift_detected(MockDataPreprocessor, MockDriftDetector):
    baseline_data = pd.DataFrame(
        {"feature1": [1, 2], "feature2": [3, 4], TARGET_VARIABLE: [0, 1]}
    )
    live_data = pd.DataFrame(
        {"feature1": [5, 6], "feature2": [7, 8], TARGET_VARIABLE: [1, 0]}
    )

    mock_preprocessor = MockDataPreprocessor.return_value
    mock_preprocessor.preprocess.side_effect = lambda data: data
    mock_preprocessor.categorize.side_effect = lambda data: data

    mock_drift_detector = MockDriftDetector.return_value
    mock_drift_detector.detect_drift.return_value = True

    print(
        f"Mock detect_drift return value: {mock_drift_detector.detect_drift.return_value}"
    )

    pipeline.execute(baseline_data, live_data)

    mock_trainer.train_and_register.assert_called_once()


@patch("model_trainer.retrainer.DataPreprocessor")
def test_processed_data(MockDataPreprocessor):
    data = pd.DataFrame({"feature1": [1, 2], "feature2": [3, 4]})

    mock_preprocessor = MockDataPreprocessor.return_value
    mock_preprocessor.preprocess.side_effect = lambda df: df
    mock_preprocessor.categorize.side_effect = lambda df: df

    result = pipeline.processed_data(data)

    print(f"Mock preprocess call count: {mock_preprocessor.preprocess.call_count}")
    print(f"Mock categorize call count: {mock_preprocessor.categorize.call_count}")

    mock_preprocessor.preprocess.assert_called_once_with(data)
    mock_preprocessor.categorize.assert_called_once_with(data)

    assert result.equals(data), "The result does not match the expected data."


def test_contacted_data():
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

    expected_X = pd.DataFrame(
        {
            "feature1": [1, 2, 5, 6],
            "feature2": [3, 4, 7, 8],
        }
    )
    expected_y = pd.Series([0, 1, 1, 0], name=TARGET_VARIABLE)

    X, y = pipeline.contacted_data(baseline_data, live_data)

    pd.testing.assert_frame_equal(X, expected_X)
    pd.testing.assert_series_equal(y, expected_y)
