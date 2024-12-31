import numpy as np
import os
from dotenv import load_dotenv
from scipy.stats import ks_2samp, entropy

load_dotenv(dotenv_path="config/.env")

DRIFT_DETECTION_THRESHOLD = float(os.getenv("DRIFT_DETECTION_THRESHOLD", 0.1))


class DriftDetector:
    def __init__(self):
        self.threshold = DRIFT_DETECTION_THRESHOLD

    def detect_drift(self, baseline_data, live_data):
        drift_metrics = {}
        for column in baseline_data.columns:
            if np.issubdtype(baseline_data[column].dtype, np.number):
                _, p_value = ks_2samp(baseline_data[column], live_data[column])
                drift_metrics[column] = p_value
            else:
                baseline_dist = baseline_data[column].value_counts(normalize=True)
                live_dist = live_data[column].value_counts(normalize=True)
                drift_metrics[column] = entropy(baseline_dist, live_dist)

        return {
            col: score for col, score in drift_metrics.items() if score < self.threshold
        }
