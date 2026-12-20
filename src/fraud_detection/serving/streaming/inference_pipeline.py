# src/fraud_detection/serving/streaming/inference_pipeline.py

import pandas as pd
import joblib

from fraud_detection.serving.model_bundles import lightgbm_bundle_paths


class StreamingFraudScorer:

    def __init__(self):
        paths = lightgbm_bundle_paths()
        print("Loading feature transformer...")
        self.fe_engine = joblib.load(paths["transformer"])

        print("Loading trained model...")
        self.model = joblib.load(paths["model"])

    def score_transaction(self, transaction_dict: dict) -> float:
        # Convert single record to DataFrame
        df = pd.DataFrame([transaction_dict])

        # Transform (NO FIT)
        X_transformed = self.fe_engine.transform(df)

        # Predict probability
        probability = self.model.predict_proba(X_transformed)[:, 1][0]

        return float(probability)


def main():
    # Example simulated streaming event
    sample_transaction = {
        "TransactionID": 999999,
        "TransactionDT": 86400,
        "TransactionAmt": 120.5,
        "card1": 1000,
        "card2": 111,
        "card3": 150,
        "card4": "visa",
        "addr1": 325
    }

    scorer = StreamingFraudScorer()

    probability = scorer.score_transaction(sample_transaction)

    print(f"Fraud probability: {probability}")


if __name__ == "__main__":
    main()
