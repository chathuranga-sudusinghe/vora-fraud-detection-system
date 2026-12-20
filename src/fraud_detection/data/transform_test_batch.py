# ------------------------------------------------------------
# Batch Feature Transformation Script
#
# Purpose:
# Convert processed test data into model-ready features using
# the previously trained feature transformer.
#
# Pipeline stage:
# Processed Data → Feature Transformer → Curated Data
#
# This ensures the test data is transformed exactly the same
# way as training data.
# ------------------------------------------------------------

import pandas as pd
import joblib

from fraud_detection.paths import workspace_root
from fraud_detection.serving.model_bundles import lightgbm_bundle_paths

# ------------------------------------------------------------
# Directory configuration
# ------------------------------------------------------------
PROJECT_ROOT = workspace_root()

PROCESSED_DIR = PROJECT_ROOT / "lakehouse" / "processed"
CURATED_DIR = PROJECT_ROOT / "lakehouse" / "curated"

def main():
    transformer_path = lightgbm_bundle_paths(PROJECT_ROOT)["transformer"]

    # ------------------------------------------------------------
    # Load processed dataset
    # ------------------------------------------------------------
    print("Loading processed test batch...")
    df = pd.read_parquet(PROCESSED_DIR / "test_merged.parquet")

    # ------------------------------------------------------------
    # Load trained feature transformer
    # ------------------------------------------------------------
    print("Loading fitted feature transformer...")
    fe_engine = joblib.load(transformer_path)

    # ------------------------------------------------------------
    # Apply transformation (IMPORTANT: transform only)
    # ------------------------------------------------------------
    print("Applying transform (NO FIT)...")
    X_transformed = fe_engine.transform(df)

    # ------------------------------------------------------------
    # Ensure curated directory exists
    # ------------------------------------------------------------
    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Save transformed dataset
    # ------------------------------------------------------------
    output_path = CURATED_DIR / "test_batch_curated.parquet"
    X_transformed.to_parquet(output_path, index=False)

    print(f"Curated batch file saved to: {output_path}")

# ------------------------------------------------------------
# Script entry point
# Allows script to be executed from terminal or Airflow
# ------------------------------------------------------------
if __name__ == "__main__":
    main()
