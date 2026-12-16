from pathlib import Path
import re


CATBOOST_BUNDLE_DIR = Path("artifacts/models/catboost")
LEGACY_MODEL_DIR = Path("model_artifacts")
LEGACY_CATBOOST_MODEL_VERSION = "v2"


def is_catboost_model_version(value: object) -> bool:
    return isinstance(value, str) and (
        value == LEGACY_CATBOOST_MODEL_VERSION
        or re.fullmatch(r"catboost-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", value) is not None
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
