import os
import re
from pathlib import Path

CATBOOST_BUNDLE_DIR = Path("artifacts/models/catboost")
CATBOOST_RELEASE_TARGET = "v0.5.0"
LEGACY_MODEL_DIR = Path("model_artifacts")
LEGACY_LIGHTGBM_MODEL_VERSION = "v1"
LEGACY_CATBOOST_MODEL_VERSION = "v2"

LIGHTGBM_BUNDLE_FILES = {
    "model": "model.joblib",
    "transformer": "feature_transformer.joblib",
    "feature_columns": "feature_columns.json",
    "metadata": "metadata.json",
    "threshold": "threshold.json",
}

LEGACY_LIGHTGBM_BUNDLE_FILES = {
    "model": "fraud_lgbm_v1.joblib",
    "transformer": "feature_transformer_v1.joblib",
    "feature_columns": "feature_columns_v1.json",
    "threshold": "threshold_v1.json",
}


def configured_model_root(project_root: Path = Path(".")) -> Path | None:
    root = os.environ.get("FDS_MODEL_ROOT")
    return project_root / root if root else None


def lightgbm_bundle_paths(project_root: Path = Path(".")) -> dict[str, Path]:
    model_root = configured_model_root(project_root)
    if model_root is None:
        directory = project_root / LEGACY_MODEL_DIR
        filenames = LEGACY_LIGHTGBM_BUNDLE_FILES
    else:
        directory = model_root / "lightgbm"
        filenames = LIGHTGBM_BUNDLE_FILES
    paths = {name: directory / filename for name, filename in filenames.items()}
    if model_root is not None:
        missing = [path.name for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Incomplete LightGBM bundle in {directory}: missing {', '.join(missing)}"
            )
    return paths


def is_catboost_model_version(value: object) -> bool:
    return isinstance(value, str) and (
        value == LEGACY_CATBOOST_MODEL_VERSION
        or re.fullmatch(
            rf"catboost-(?:{re.escape(CATBOOST_RELEASE_TARGET)}-)?"
            r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}",
            value,
        ) is not None
    )


CATBOOST_BUNDLE_FILES = {
    "model": "model.joblib",
    "transformer": "feature_transformer.joblib",
    "feature_columns": "feature_columns.json",
    "metadata": "metadata.json",
    "threshold": "threshold.json",
    "evaluation_report": "evaluation_report.json",
}

LEGACY_CATBOOST_BUNDLE_FILES = {
    "model": "fraud_catboost_v2.joblib",
    "transformer": "feature_transformer_v2.joblib",
    "feature_columns": "feature_columns_v2.json",
    "metadata": "metadata_v2.json",
    "threshold": "threshold_v2.json",
    "evaluation_report": "model_v2_evaluation_report.json",
}
