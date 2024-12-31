import pandas as pd
from unittest.mock import patch
import pandas.testing as pdt
from data_engineer.data_handler import (
    DataPreprocessor,
)

preprocessor = DataPreprocessor()


def test_remove_nan():
    df = pd.DataFrame({"col1": [1, 2, None, 4], "col2": [None, 2, 3, 4]})
    expected_df = pd.DataFrame(
        {
            "col1": [2.0, 4.0],
            "col2": [2.0, 4.0],
        }
    ).reset_index(drop=True)

    result = preprocessor.remove_nan(df).reset_index(drop=True)
    pd.testing.assert_frame_equal(result, expected_df)


@patch("sklearn.preprocessing.LabelEncoder.fit_transform")
def test_categorize(mock_fit_transform):
    df = pd.DataFrame({"col1": ["A", "B", "A"], "col2": [1, 2, 3]})
    mock_fit_transform.side_effect = lambda x: (
        [0, 1, 0] if list(x) == ["A", "B", "A"] else x
    )

    result = preprocessor.categorize(df)

    mock_fit_transform.assert_called()

    assert "col1" in result.columns, "'col1' is not in the result DataFrame"
    assert result["col1"].isin([0, 1]).all(), "Encoded values in 'col1' are incorrect"


def test_preprocess():
    df = pd.DataFrame(
        {"Unnamed: 0": [1, 2, 3], "col1": [4, None, 6], "col2": [7, 8, None]}
    )
    expected_df = pd.DataFrame({"col1": [4.0], "col2": [7.0]}).reset_index(drop=True)

    result = preprocessor.preprocess(df).reset_index(drop=True)
    pdt.assert_frame_equal(result, expected_df)
