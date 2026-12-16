import json

import joblib
import pandas as pd

from fraud_detection.serving.model_bundles import (
    LEGACY_LIGHTGBM_MODEL_VERSION,
    lightgbm_bundle_paths,
)


class FraudPredictor:
    def __init__(self):
        paths = lightgbm_bundle_paths()
        self.model_version = LEGACY_LIGHTGBM_MODEL_VERSION
        if "metadata" in paths:
            with paths["metadata"].open(encoding="utf-8") as f:
                metadata = json.load(f)
            version = (
                metadata.get("model_version") if isinstance(metadata, dict) else None
            )
            if not isinstance(version, str) or not version.strip():
                raise ValueError("LightGBM metadata must identify the model version")
            self.model_version = version
        self.model = joblib.load(paths["model"])
        self.feature_engine = joblib.load(paths["transformer"])

        with paths["threshold"].open(encoding="utf-8") as f:
            self.threshold = json.load(f)["threshold"]

        with paths["feature_columns"].open(encoding="utf-8") as f:
            self.feature_columns = json.load(f)

    def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
        # Apply feature engineering
        X = self.feature_engine.transform(input_df)

        # Align columns (safety)
        X = X[self.feature_columns]

        # Predict probability
        y_proba = self.model.predict_proba(X)[:, 1]

        # Apply threshold
        y_pred = (y_proba >= self.threshold).astype(int)

        # Return results
        result = input_df.copy()
        result["fraud_probability"] = y_proba
        result["fraud_prediction"] = y_pred

        return result
