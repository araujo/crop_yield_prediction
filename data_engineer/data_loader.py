import pandas as pd


class DataLoader:
    @staticmethod
    def load_full_data(file_path):
        return pd.read_csv(file_path)

    @staticmethod
    def load_partial_data(file_path, fraction=0.8, random_state=None):
        """
        Loads a random fraction of the data from a CSV file.

        Args:
            file_path (str): Path to the CSV file.
            fraction (float): Fraction of rows to load (default is 0.8 for 80%).
            random_state (int, optional): Random seed for reproducibility (default is None).

        Returns:
            pd.DataFrame: A DataFrame containing the sampled data.
        """
        data = pd.read_csv(file_path)

        sampled_data = data.sample(frac=fraction, random_state=random_state)

        return sampled_data
