import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def remove_nan(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove NaN values from the dataset."""
        return df.dropna()

    def categorize(self, df: pd.DataFrame) -> pd.DataFrame:
        categorized_df = df.copy()
        categorical_columns = categorized_df.select_dtypes(
            include=["object"]
        ).columns.tolist()
        label_encoder = LabelEncoder()
        for column in categorical_columns:
            categorized_df[column] = label_encoder.fit_transform(categorized_df[column])

        return categorized_df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform all preprocessing steps."""
        df = self.remove_nan(df)
        if "Unnamed: 0" in df.columns:
            df.drop("Unnamed: 0", axis=1, inplace=True)
        return df
