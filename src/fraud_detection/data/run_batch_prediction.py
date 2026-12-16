# ------------------------------------------------------------
# Batch Prediction Pipeline
#
# Purpose:
# Run fraud predictions on curated test batch data using
# the trained LightGBM model.
#
# Flow:
# Curated Data → Load Model → Predict Probabilities → Save Results
# ------------------------------------------------------------

from pathlib import Path
import pandas as pd
import joblib
from fraud_detection.training.run_manifest import new_run_id, build_batch_manifest, write_manifest

from fraud_detection.paths import workspace_root
from fraud_detection.serving.model_bundles import lightgbm_bundle_paths


# ------------------------------------------------------------
# Define important project directories
# ------------------------------------------------------------
PROJECT_ROOT = workspace_root()

CURATED_DIR = PROJECT_ROOT / "lakehouse" / "curated"


def main() -> Path:
    model_path = lightgbm_bundle_paths(PROJECT_ROOT)["model"]

    # ------------------------------------------------------------
    # Load curated batch dataset
    # ------------------------------------------------------------
    print("Loading curated batch data...")
    X = pd.read_parquet(CURATED_DIR / "test_batch_curated.parquet")

    # ------------------------------------------------------------
    # Load trained model
    # ------------------------------------------------------------
    print("Loading trained model...")
    model = joblib.load(model_path)

    # ------------------------------------------------------------
    # Generate fraud probability predictions
    # ------------------------------------------------------------
    print("Generating fraud probabilities...")
    probabilities = model.predict_proba(X)[:, 1]

    # ------------------------------------------------------------
    # Attach predictions to dataset
    # ------------------------------------------------------------
    results = X.copy()
    results["fraud_probability"] = probabilities

    # ------------------------------------------------------------
    # Save prediction results
    # ------------------------------------------------------------
    output_path = CURATED_DIR / "test_batch_predictions.parquet"
    results.to_parquet(output_path, index=False)

    print(f"Batch predictions saved to: {output_path}")
    return model_path


# ------------------------------------------------------------
# Script entry point
# Allows the script to run from terminal
# ------------------------------------------------------------
if __name__ == "__main__":

    # Run main batch prediction pipeline
    model_path = main()

    # ------------------------------------------------------------
    # RUN MANIFEST
    # Track this batch scoring run for reproducibility
    # ------------------------------------------------------------
    RUN_ID = new_run_id("batch")

    # Paths used in this batch run
    curated_path = CURATED_DIR / "test_batch_curated.parquet"
    predictions_path = CURATED_DIR / "test_batch_predictions.parquet"

    # Build batch run manifest
    manifest = build_batch_manifest(
        project_root=PROJECT_ROOT,
        run_id=RUN_ID,
        stage="batch_scoring",
        curated_parquet=curated_path,
        predictions_parquet=predictions_path,
        model_path=model_path,
    )

    # Save manifest file
    write_manifest(manifest, PROJECT_ROOT / "artifacts" / "runs" / RUN_ID)

    # Print run id for tracking
    print(f"[RUN_ID] {RUN_ID}")
