"""Score a curated batch with the selected LightGBM bundle."""

import json
from os import fstat
from pathlib import Path

import joblib
import pandas as pd

from vora_fds.paths import workspace_root
from vora_fds.serving.model_bundles import (
    LEGACY_LIGHTGBM_MODEL_VERSION,
    lightgbm_bundle_paths,
)
from vora_fds.training.run_manifest import (
    build_batch_manifest,
    file_sha256,
    new_run_id,
    write_manifest,
)

PROJECT_ROOT = workspace_root()
CURATED_DIR = PROJECT_ROOT / "lakehouse" / "curated"
CURATED_FILENAME = "test_batch_curated.parquet"
PREDICTIONS_FILENAME = "test_batch_predictions.parquet"


def _feature_columns(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as source:
        names = json.load(source)
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(names) != len(set(names))
    ):
        raise ValueError(
            "LightGBM feature columns must be a nonempty list of unique names."
        )
    return names


def _model_version(metadata_path: Path | None) -> str:
    if metadata_path is None:
        return LEGACY_LIGHTGBM_MODEL_VERSION
    with metadata_path.open(encoding="utf-8") as source:
        metadata = json.load(source)
    version = metadata.get("model_version") if isinstance(metadata, dict) else None
    if not isinstance(version, str) or not version.strip():
        raise ValueError("LightGBM metadata must identify the model version.")
    return version


def _score_batch(curated_path: Path, predictions_path: Path) -> tuple[Path, str, str]:
    paths = lightgbm_bundle_paths(PROJECT_ROOT)
    model_path = paths["model"]
    expected_columns = _feature_columns(paths["feature_columns"])
    model_version = _model_version(paths.get("metadata"))

    print("Loading curated batch data...")
    features = pd.read_parquet(curated_path)
    if list(features.columns) != expected_columns:
        raise ValueError(
            "Curated batch columns must exactly match the LightGBM feature order."
        )

    print("Loading trained model...")
    # Hash and load the same open file so replacing its path cannot change what is loaded.
    with model_path.open("rb") as source:
        before = fstat(source.fileno())
        model_sha256 = file_sha256(source)
        source.seek(0)
        model = joblib.load(source)
        after = fstat(source.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("LightGBM model file changed while loading.")
    if model.booster_.feature_name() != expected_columns:
        raise ValueError(
            "LightGBM booster feature names must exactly match the bundle feature order."
        )

    print("Generating fraud probabilities...")
    results = features.copy()
    results["fraud_probability"] = model.predict_proba(features)[:, 1]
    results.to_parquet(predictions_path, index=False)
    print(f"Batch predictions saved to: {predictions_path}")
    return model_path, model_version, model_sha256


def main() -> Path:
    model_path, _, _ = _score_batch(
        CURATED_DIR / CURATED_FILENAME,
        CURATED_DIR / PREDICTIONS_FILENAME,
    )
    return model_path


def run_with_manifest() -> str:
    curated_path = CURATED_DIR / CURATED_FILENAME
    predictions_path = CURATED_DIR / PREDICTIONS_FILENAME
    model_path, model_version, model_sha256 = _score_batch(
        curated_path, predictions_path
    )

    run_id = new_run_id("batch")
    manifest = build_batch_manifest(
        project_root=PROJECT_ROOT,
        run_id=run_id,
        stage="batch_scoring",
        curated_parquet=curated_path,
        predictions_parquet=predictions_path,
        model_path=model_path,
        model_version=model_version,
        model_sha256=model_sha256,
    )
    write_manifest(manifest, PROJECT_ROOT / "artifacts" / "runs" / run_id)
    return run_id


if __name__ == "__main__":
    print(f"[RUN_ID] {run_with_manifest()}")
