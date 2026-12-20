import pandas as pd

from fraud_detection.serving.predict_lightgbm import FraudPredictor

# ----------------------------------
# Preprocessing
# ----------------------------------
def apply_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype("category")
    return df

# ----------------------------------
# Prediction Function
# ----------------------------------
def predict(input_dict: dict) -> dict:
    result = FraudPredictor().predict(pd.DataFrame([input_dict])).iloc[0]
    return {
        "fraud_probability": float(result["fraud_probability"]),
        "prediction": int(result["fraud_prediction"]),
    }
