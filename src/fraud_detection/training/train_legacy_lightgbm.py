"""
Training Pipeline
-----------------
Orchestrates full model training workflow.
"""

from fraud_detection.paths import workspace_root
"""  
# def format 

def run_training_pipeline(...):
    Feature engineering
    Model training
    Threshold optimization
    Evaluation
    Save artifacts
    return metrics

def call  

"""

import joblib
import json
import pandas as pd

from fraud_detection.features.lightgbm_features import FraudFeatureEngineeringEngine
from fraud_detection.training.train_lightgbm import train_lightgbm
from fraud_detection.evaluation.evaluate import evaluate_model
from fraud_detection.evaluation.threshold import find_optimal_threshold
from pathlib import Path
from fraud_detection.training.run_manifest import new_run_id, build_training_manifest, write_manifest

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

LIGHTGBM_CANDIDATE_ROOT = workspace_root() / "artifacts" / "models" / "lightgbm"

def run_training_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    artifact_dir: Path,
) -> dict:
    """
    Full training workflow.
    """

    candidate_root = LIGHTGBM_CANDIDATE_ROOT.resolve()
    if candidate_root != LIGHTGBM_CANDIDATE_ROOT:
        raise ValueError("LightGBM candidate root must not use symlinks.")
    artifact_dir = artifact_dir.resolve()
    if artifact_dir == candidate_root or not artifact_dir.is_relative_to(candidate_root):
        raise ValueError(f"Use a new run directory under {candidate_root}.")
    # Reserve a unique run directory before training. Existing bundles cannot be overwritten.
    artifact_dir.mkdir(parents=True, exist_ok=False)

    # --------------------------
    # 1️⃣ Feature Engineering
    # --------------------------
    transformer = FraudFeatureEngineeringEngine()
    X_train, X_val = transformer.fit_transform(X_train, X_val)

    # --------------------------
    # 2️⃣ Model Training
    # --------------------------

    model, y_prob = train_lightgbm(    # "return model, y_prob" From ml\training\train_lgbm.py 
        X_train,
        y_train,
        X_val,
        y_val,
        categorical_cols=transformer.categorical_cols,
    )

    # --------------------------
    # 3️⃣ Threshold Optimization
    # --------------------------
    optimal_threshold = find_optimal_threshold(   # "return thresholds[best_idx]" from ml\utils\threshold.py
        y_true=y_val.to_numpy(),
        y_proba=y_prob,
        target_recall=0.95,
    )

    # --------------------------
    # 4️⃣ Evaluation (Evaluate model using optimal threshold)
    # --------------------------
    metrics = evaluate_model(     # "return {"roc_auc": roc_auc, "accuracy": accuracy, ......}" from src/fraud_detection/evaluation/evaluate.py
        y_true=y_val,
        y_proba=pd.Series(y_prob, index=y_val.index),
        threshold=optimal_threshold,
)
    # --------------------------
    # 5️⃣ Save Artifacts
    # --------------------------
    joblib.dump(model, artifact_dir / "model.joblib")
    joblib.dump(transformer, artifact_dir / "feature_transformer.joblib")
    
    metadata = {
        "model_family": "lightgbm",
        "model_version": artifact_dir.name,
        "best_iteration": model.best_iteration_,
        "optimal_threshold": optimal_threshold,
        "n_features": X_train.shape[1],
    }

    with (artifact_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f)

    feature_columns = list(X_train.columns)

    with (artifact_dir / "feature_columns.json").open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f)

    with (artifact_dir / "threshold.json").open("w", encoding="utf-8") as f:
        json.dump({"threshold": optimal_threshold}, f)

    return metrics #-------------------------------------------------------->#
                                                                             #
# =====================                                                      
# ENTRY POINT                                                                #
# =====================                                                      
                                                                             #
if __name__ == "__main__":                                                   
                                                                             #
    import pandas as pd                                      

    logger.info("Starting training pipeline execution...")                   #
    PROJECT_ROOT = workspace_root()
    RUN_ID = new_run_id("lightgbm")
    artifact_dir = LIGHTGBM_CANDIDATE_ROOT / RUN_ID

    # Load pre-split datasets                                                
    X_train = pd.read_parquet("lakehouse/splits/X_train.parquet")            #
    X_val = pd.read_parquet("lakehouse/splits/X_val.parquet")                     
    y_train = pd.read_parquet("lakehouse/splits/y_train.parquet").squeeze()  #
    y_val = pd.read_parquet("lakehouse/splits/y_val.parquet").squeeze()
                                                                             #
    metrics = run_training_pipeline(       #<------------------------------- #
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        artifact_dir=artifact_dir,
    )

    logger.info("Training completed successfully.")
    logger.info(f"Final metrics: {metrics}")


     # --- RUN MANIFEST (training) ---
    
    # Inputs/outputs you actually have in THIS script
    train_parquet_path = PROJECT_ROOT / "lakehouse" / "splits" / "X_train.parquet" 

    # outputs produced by this script
    model_path = artifact_dir / "model.joblib"

    manifest = build_training_manifest(
        project_root=PROJECT_ROOT,
        run_id=RUN_ID,
        stage="training",
        train_parquet=train_parquet_path,
        model_path=model_path,
        metrics=metrics,    # output from evaluate_model(...)
        extra_outputs={
            "transformer_path": str(artifact_dir / "feature_transformer.joblib"),
            "metadata_path": str(artifact_dir / "metadata.json"),
            "threshold_path": str(artifact_dir / "threshold.json"),
            "feature_columns_path": str(artifact_dir / "feature_columns.json"),

            # record split inputs too (repro)
            "x_train_parquet": str(PROJECT_ROOT / "lakehouse" / "splits" / "X_train.parquet"),
            "x_val_parquet": str(PROJECT_ROOT / "lakehouse" / "splits" / "X_val.parquet"),
            "y_train_parquet": str(PROJECT_ROOT / "lakehouse" / "splits" / "y_train.parquet"),
            "y_val_parquet": str(PROJECT_ROOT / "lakehouse" / "splits" / "y_val.parquet"),
        },
    )

    write_manifest(manifest, PROJECT_ROOT / "artifacts" / "runs" / RUN_ID)
    print(f"[RUN_ID] {RUN_ID}")

