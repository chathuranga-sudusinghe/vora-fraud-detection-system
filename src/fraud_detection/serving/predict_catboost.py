import json
import math
import pathlib
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fraud_detection.serving.model_bundles import (
    CATBOOST_BUNDLE_DIR,
    CATBOOST_BUNDLE_FILES,
    LEGACY_CATBOOST_BUNDLE_FILES,
    LEGACY_MODEL_DIR,
    configured_model_root,
    is_catboost_model_version,
)

EXPECTED_FEATURE_COUNT = 831
EXPECTED_MODEL_FAMILY = "catboost"
EXPECTED_THRESHOLD = 0.10


class CatBoostPredictor:
    def __init__(self, artifact_dir: str | Path | None = None):
        model_root = configured_model_root()
        self._use_configured_root = artifact_dir is None and model_root is not None
        if artifact_dir is not None:
            self.artifact_dir = Path(artifact_dir)
        elif model_root is not None:
            self.artifact_dir = model_root / "catboost"
        else:
            self.artifact_dir = CATBOOST_BUNDLE_DIR if CATBOOST_BUNDLE_DIR.exists() else LEGACY_MODEL_DIR
        self.model: Any | None = None
        self.feature_engine: Any | None = None
        self.feature_columns: list[str] | None = None
        self.metadata: dict[str, Any] | None = None
        self.threshold: float | None = None
        self._loaded = False

    def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
        self._ensure_loaded()

        if self.feature_engine is None or self.model is None:
            raise RuntimeError("CatBoost artifacts are not loaded")
        if self.feature_columns is None or self.threshold is None or self.metadata is None:
            raise RuntimeError("CatBoost metadata is not loaded")

        transformed = self.feature_engine.transform(input_df)
        missing_features = [
            feature for feature in self.feature_columns if feature not in transformed.columns
        ]
        if missing_features:
            raise ValueError(
                "CatBoost transformed features are missing required columns: "
                f"{missing_features[:10]}"
            )

        transformed = transformed.reindex(columns=self.feature_columns)
        if transformed.isnull().any().any():
            raise ValueError("CatBoost transformed features contain null values")
        if transformed.shape[1] != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"CatBoost requires {EXPECTED_FEATURE_COUNT} features; "
                f"found {transformed.shape[1]}"
            )

        y_proba = self.model.predict_proba(transformed)[:, 1]
        y_pred = (y_proba >= self.threshold).astype(int)

        result = input_df.copy()
        result["fraud_probability"] = y_proba
        result["fraud_prediction"] = y_pred
        result["threshold"] = self.threshold
        result["model_version"] = self.metadata["model_version"]
        result["model_family"] = EXPECTED_MODEL_FAMILY
        result["feature_count"] = EXPECTED_FEATURE_COUNT
        return result

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        bundle_files = LEGACY_CATBOOST_BUNDLE_FILES
        if self._use_configured_root or self.artifact_dir == CATBOOST_BUNDLE_DIR or any(
            (self.artifact_dir / filename).exists() for filename in CATBOOST_BUNDLE_FILES.values()
        ):
            bundle_files = CATBOOST_BUNDLE_FILES
        artifact_paths = {
            name: self.artifact_dir / filename
            for name, filename in bundle_files.items()
            if name != "evaluation_report"
        }
        missing_paths = [
            str(path) for path in artifact_paths.values() if not path.exists()
        ]
        if missing_paths:
            raise FileNotFoundError(
                f"Missing CatBoost artifact files: {missing_paths}"
            )

        self.model = _load_joblib_path(artifact_paths["model"])
        self.feature_engine = _load_joblib_path(artifact_paths["transformer"])
        self.feature_columns = _load_json(artifact_paths["feature_columns"])
        self.metadata = _load_json(artifact_paths["metadata"])
        threshold_payload = _load_json(artifact_paths["threshold"])

        self._validate_loaded_artifacts(threshold_payload)
        self._loaded = True

    def _validate_loaded_artifacts(self, threshold_payload: Any) -> None:
        if not isinstance(self.feature_columns, list):
            raise ValueError("CatBoost feature column file must contain a list")
        if len(self.feature_columns) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"CatBoost feature column file must contain "
                f"{EXPECTED_FEATURE_COUNT} features; found {len(self.feature_columns)}"
            )

        if not isinstance(self.metadata, dict):
            raise ValueError("CatBoost metadata must contain an object")
        if not is_catboost_model_version(self.metadata.get("model_version")):
            raise ValueError("CatBoost metadata has an invalid model_version")
        if self.metadata.get("model_family") != EXPECTED_MODEL_FAMILY:
            raise ValueError("CatBoost metadata model_family must be catboost")
        if self.metadata.get("n_features") != EXPECTED_FEATURE_COUNT:
            raise ValueError("CatBoost metadata n_features must be 831")

        if not isinstance(threshold_payload, dict):
            raise ValueError("CatBoost threshold file must contain an object")
        threshold = threshold_payload.get("threshold")
        if not isinstance(threshold, (int, float)):
            raise ValueError("CatBoost threshold file threshold must be numeric")
        self.threshold = float(threshold)
        if (
            not math.isfinite(self.threshold)
            or abs(self.threshold - EXPECTED_THRESHOLD) > 1e-12
        ):
            raise ValueError("CatBoost threshold file threshold must be 0.10")
        metadata_threshold = float(self.metadata.get("threshold"))
        if (
            not math.isfinite(metadata_threshold)
            or abs(metadata_threshold - EXPECTED_THRESHOLD) > 1e-12
        ):
            raise ValueError("CatBoost metadata threshold must be 0.10")


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as json_file:
        return json.load(json_file)


def _load_joblib_path(path: Path) -> Any:
    if sys.platform != "win32":
        return joblib.load(path)

    original_posix_path = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        return joblib.load(path)
    finally:
        pathlib.PosixPath = original_posix_path
