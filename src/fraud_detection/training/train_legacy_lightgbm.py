"""
Training Pipeline
-----------------
Orchestrates full model training workflow.
"""

import argparse
import json
import logging
import subprocess
from os import fstat
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection.evaluation.evaluate import evaluate_model
from fraud_detection.evaluation.threshold import find_optimal_threshold
from fraud_detection.features.lightgbm_features import FraudFeatureEngineeringEngine
from fraud_detection.paths import workspace_root
from fraud_detection.training.run_manifest import (
    build_training_manifest,
    file_sha256,
    get_git_sha,
    new_run_id,
    write_manifest,
)
from fraud_detection.training.train_lightgbm import train_lightgbm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

LIGHTGBM_CANDIDATE_ROOT = workspace_root() / "tmp" / "lightgbm"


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

    candidate_root = LIGHTGBM_CANDIDATE_ROOT
    if candidate_root.resolve() != candidate_root:
        raise ValueError("LightGBM candidate root must not use symlinks.")
    artifact_dir = artifact_dir.absolute()
    if (
        artifact_dir.resolve() != artifact_dir
        or artifact_dir.parent != candidate_root
    ):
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

    return metrics


def read_split(path: Path) -> tuple[pd.DataFrame, str]:
    # Both reads use the same open file, even if its pathname is replaced.
    with path.open("rb") as source:
        before = fstat(source.fileno())
        digest = file_sha256(source)
        source.seek(0)
        frame = pd.read_parquet(source)
        after = fstat(source.fileno())

    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed while reading {path.name}.")
    return frame, digest


def require_clean_source(project_root: Path) -> str:
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=project_root,
        text=True,
    )
    if status.strip():
        raise ValueError("LightGBM candidate generation requires a clean Git checkout.")
    git_sha = get_git_sha(project_root)
    if git_sha is None:
        raise ValueError("Unable to identify the LightGBM training source revision.")
    return git_sha


def main(*, split_cutoff_day: int | None = None) -> Path:
    project_root = workspace_root()
    git_sha = require_clean_source(project_root)

    run_id = new_run_id("lightgbm")
    artifact_dir = LIGHTGBM_CANDIDATE_ROOT / run_id
    split_dir = project_root / "lakehouse" / "splits"
    split_inputs = {}
    frames = {}
    for filename in ("X_train.parquet", "X_val.parquet", "y_train.parquet", "y_val.parquet"):
        path = split_dir / filename
        frame, digest = read_split(path)
        frames[path.stem] = frame
        split_inputs[f"{path.stem.lower()}_parquet"] = (path, digest)

    metrics = run_training_pipeline(
        X_train=frames["X_train"],
        y_train=frames["y_train"].squeeze(axis="columns"),
        X_val=frames["X_val"],
        y_val=frames["y_val"].squeeze(axis="columns"),
        artifact_dir=artifact_dir,
    )
    if require_clean_source(project_root) != git_sha:
        raise ValueError("LightGBM training source revision changed during the run.")
    manifest = build_training_manifest(
        project_root=project_root,
        run_id=run_id,
        git_sha=git_sha,
        split_inputs=split_inputs,
        split_cutoff_day=split_cutoff_day,
        model_path=artifact_dir / "model.joblib",
        metrics=metrics,
        extra_outputs={
            "transformer_path": str(artifact_dir / "feature_transformer.joblib"),
            "metadata_path": str(artifact_dir / "metadata.json"),
            "threshold_path": str(artifact_dir / "threshold.json"),
            "feature_columns_path": str(artifact_dir / "feature_columns.json"),
        },
    )
    manifest_path = write_manifest(manifest, artifact_dir)
    logger.info("Training completed. Manifest written to %s", manifest_path)
    logger.info("Final metrics: %s", metrics)
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a LightGBM rollback candidate.")
    parser.add_argument(
        "--split-cutoff-day",
        type=int,
        help="Last Train day from the verified chronological split record.",
    )
    args = parser.parse_args()
    print(f"[RUN_ID] {main(split_cutoff_day=args.split_cutoff_day).parent.name}")
