from __future__ import annotations

import json
from os import fstat
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from vora_fds.evaluation.threshold import find_optimal_threshold
from vora_fds.evaluation.threshold_evaluation import (
    evaluate_candidate_thresholds,
)
from vora_fds.evaluation.threshold_selection import (
    select_candidate_operating_threshold,
)
from vora_fds.features.catboost_features import CatBoostFeatureTransformer
from vora_fds.paths import workspace_root
from vora_fds.training.run_manifest import file_sha256
from vora_fds.training.train_lightgbm_candidate import fit_lightgbm_candidate

PROJECT_ROOT = workspace_root()
RAW_DATA_DIR = PROJECT_ROOT / "lakehouse" / "raw"
ARTIFACT_DIR = PROJECT_ROOT / "tmp" / "historical-lightgbm-experiment"

DEFAULT_TRANSACTION_PATH = RAW_DATA_DIR / "train_transaction.parquet"
DEFAULT_IDENTITY_PATH = RAW_DATA_DIR / "train_identity.parquet"

EXPERIMENT_MODEL_PATH = ARTIFACT_DIR / "model.joblib"
EXPERIMENT_TRANSFORMER_PATH = ARTIFACT_DIR / "feature_transformer.joblib"
EXPERIMENT_FEATURE_COLUMNS_PATH = ARTIFACT_DIR / "feature_columns.json"
EXPERIMENT_METADATA_PATH = ARTIFACT_DIR / "metadata.json"
EXPERIMENT_THRESHOLD_PATH = ARTIFACT_DIR / "threshold.json"

LIGHTGBM_EXPERIMENT_ARTIFACT_PATHS = {
    "model": EXPERIMENT_MODEL_PATH,
    "transformer": EXPERIMENT_TRANSFORMER_PATH,
    "feature_columns": EXPERIMENT_FEATURE_COLUMNS_PATH,
    "metadata": EXPERIMENT_METADATA_PATH,
    "threshold": EXPERIMENT_THRESHOLD_PATH,
}

LEGACY_LIGHTGBM_ARTIFACT_NAMES = {
    "fraud_lgbm_v1.joblib",
    "feature_transformer_v1.joblib",
    "feature_columns_v1.json",
    "metadata_v1.json",
    "threshold_v1.json",
}

TIME_COLUMN = "TransactionDT"
TARGET_COLUMN = "isFraud"
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
TRANSACTION_ID_COLUMN = "TransactionID"

# Raw inputs of the historical 831-feature CatBoost contract. Inputs outside
# the text group are numeric, including the remaining card, address and id fields.
_TEXT_RAW_COLUMNS = {
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    *(f"M{index}" for index in range(1, 10)),
    *(
        f"id_{index}"
        for index in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)
    ),
    "DeviceType",
    "DeviceInfo",
}
CATBOOST_RAW_INPUT_COLUMNS = [
    TIME_COLUMN,
    "TransactionAmt",
    "ProductCD",
    *(f"card{index}" for index in range(1, 7)),
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    *(f"C{index}" for index in range(1, 15)),
    *(f"D{index}" for index in range(1, 16)),
    *(f"M{index}" for index in range(1, 10)),
    *(f"V{index}" for index in range(1, 340)),
    *(f"id_{index:02d}" for index in range(1, 39)),
    "DeviceType",
    "DeviceInfo",
]


def load_full_dataset(dataset_path: str | Path) -> pd.DataFrame:
    """Load a full training dataset from a supplied CSV or Parquet path."""

    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    elif suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(
            f"Unsupported dataset file type for training data: {suffix}. "
            "Expected .parquet or .csv."
        )


def load_catboost_candidate_split(
    path: Path, expected_sha256: str
) -> tuple[pd.DataFrame, str]:
    """Read an approved split and hash the same open file."""
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".parquet"}:
        raise ValueError(f"CatBoost split must be a CSV or Parquet file: {path.name}")
    with path.open("rb") as source:
        before = fstat(source.fileno())
        digest = file_sha256(source)
        if digest != expected_sha256:
            raise ValueError(
                f"CatBoost split does not match the approved SHA-256: {path.name}."
            )
        source.seek(0)
        if suffix == ".parquet":
            frame = pd.read_parquet(source, engine="pyarrow")
        else:
            frame = pd.read_csv(source)
        after = fstat(source.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"CatBoost split changed while reading {path.name}.")
    return frame, digest


def validate_catboost_candidate_splits(
    train: pd.DataFrame, validation: pd.DataFrame
) -> None:
    """Check the approved Train and Validation inputs without reading Test."""
    for name, frame in (("Train", train), ("Validation", validation)):
        validate_time_split_required_columns(frame)
        if frame.empty or not frame.columns.is_unique:
            raise ValueError(f"{name} must contain rows and unique column names.")
        if TRANSACTION_ID_COLUMN not in frame:
            raise ValueError(f"{name} requires {TRANSACTION_ID_COLUMN}.")
        _validate_raw_input_schema(name, frame)
        ids = frame[TRANSACTION_ID_COLUMN]
        if ids.isna().any() or not ids.is_unique:
            raise ValueError(f"{name} requires nonmissing, unique transaction IDs.")
        times = frame[TIME_COLUMN]
        if (
            not pd.api.types.is_numeric_dtype(times)
            or not np.isfinite(times.to_numpy(dtype=float, na_value=np.nan)).all()
        ):
            raise ValueError(f"{name} requires finite numeric {TIME_COLUMN} values.")
        labels = frame[TARGET_COLUMN]
        if labels.isna().any() or set(labels.unique()) != {0, 1}:
            raise ValueError(f"{name} requires both binary labels in {TARGET_COLUMN}.")

    mismatched = [
        name for name in train.columns if train[name].dtype != validation[name].dtype
    ]
    if mismatched:
        raise ValueError(f"Train and Validation input dtypes differ: {mismatched}.")
    if train[TRANSACTION_ID_COLUMN].isin(validation[TRANSACTION_ID_COLUMN]).any():
        raise ValueError("Train and Validation must have disjoint transaction IDs.")
    if train[TIME_COLUMN].max() >= validation[TIME_COLUMN].min():
        raise ValueError("All Train timestamps must precede Validation timestamps.")


def _validate_raw_input_schema(name: str, frame: pd.DataFrame) -> None:
    """Require the historical raw inputs, in order, with their numeric or text role."""
    columns = [
        column
        for column in frame.columns
        if column not in (TRANSACTION_ID_COLUMN, TARGET_COLUMN)
    ]
    unexpected = sorted(set(columns) - set(CATBOOST_RAW_INPUT_COLUMNS))
    missing = [column for column in CATBOOST_RAW_INPUT_COLUMNS if column not in columns]
    if unexpected or missing:
        raise ValueError(
            f"{name} does not match the approved raw input schema; "
            f"unexpected: {unexpected[:10]}, missing: {missing[:10]}."
        )
    if columns != CATBOOST_RAW_INPUT_COLUMNS:
        raise ValueError(f"{name} raw inputs are not in the approved order.")
    wrong_type = [
        column
        for column in columns
        if not _has_supported_dtype(
            frame[column].dtype, text=column in _TEXT_RAW_COLUMNS
        )
    ]
    if wrong_type:
        raise ValueError(
            f"{name} raw inputs have unexpected dtypes: {wrong_type[:10]}."
        )


def _has_supported_dtype(dtype: Any, *, text: bool) -> bool:
    """Accept the plain dtypes that preprocessing can fill and convert to text."""
    if text:
        return dtype == object or isinstance(dtype, pd.StringDtype)
    return isinstance(dtype, np.dtype) and dtype.kind in "iuf"


def publish_directory(staging: Path, directory: Path) -> None:
    """Rename a complete staging directory without replacing an existing one."""
    directory.mkdir()
    try:
        staging.rename(directory)
    except OSError:
        directory.rmdir()
        raise


def load_transaction_identity_dataset(
    transaction_path: str | Path = DEFAULT_TRANSACTION_PATH,
    identity_path: str | Path = DEFAULT_IDENTITY_PATH,
) -> pd.DataFrame:
    """Load and left-merge IEEE transaction and identity training datasets."""

    transaction_df = load_full_dataset(transaction_path)
    identity_df = load_full_dataset(identity_path)
    return merge_transaction_identity(transaction_df, identity_df)


def merge_transaction_identity(
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame,
    *,
    id_column: str = TRANSACTION_ID_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """
    Left-merge transaction rows with optional identity/device attributes.

    The transaction dataset is the row-preserving source of truth. Identity rows
    enrich matching transactions when available and remain missing for
    non-matching transaction IDs.
    """

    if id_column not in transaction_df.columns:
        raise ValueError(f"Missing merge key in transaction dataset: {id_column}")
    if id_column not in identity_df.columns:
        raise ValueError(f"Missing merge key in identity dataset: {id_column}")
    if target_column not in transaction_df.columns:
        raise ValueError(
            f"Missing target column in transaction dataset: {target_column}"
        )
    if target_column in identity_df.columns:
        raise ValueError(
            f"Identity dataset must not contain target column: {target_column}"
        )

    return transaction_df.merge(identity_df, on=id_column, how="left")


def validate_time_split_required_columns(
    df: pd.DataFrame,
    *,
    time_column: str = TIME_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> None:
    """Validate columns required for deterministic time-based splitting."""

    missing = [col for col in [time_column, target_column] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required chronological split columns: {missing}")


def sort_by_transaction_time(
    df: pd.DataFrame,
    *,
    time_column: str = TIME_COLUMN,
) -> pd.DataFrame:
    """Return a stable TransactionDT-sorted copy without shuffling."""

    if time_column not in df.columns:
        raise ValueError(
            f"Missing required chronological split columns: ['{time_column}']"
        )

    return df.sort_values(time_column, kind="mergesort").reset_index(drop=True)


def split_by_time_order(
    df: pd.DataFrame,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    time_column: str = TIME_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split earliest rows to train, next rows to validation, latest rows to test."""

    validate_time_split_required_columns(
        df,
        time_column=time_column,
        target_column=target_column,
    )
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)

    sorted_df = sort_by_transaction_time(df, time_column=time_column)
    row_count = len(sorted_df)
    if row_count < 3:
        raise ValueError("Time-based split requires at least 3 rows.")

    train_end = int(row_count * train_ratio)
    val_end = train_end + int(row_count * val_ratio)

    if train_end == 0 or val_end == train_end or val_end >= row_count:
        raise ValueError(
            "Time-based split ratios produced an empty train, validation, "
            "or test split."
        )

    train_df = sorted_df.iloc[:train_end].reset_index(drop=True)
    val_df = sorted_df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = sorted_df.iloc[val_end:].reset_index(drop=True)
    return train_df, val_df, test_df


def separate_target(
    df: pd.DataFrame,
    *,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features from the fraud target column."""

    if target_column not in df.columns:
        raise ValueError(f"Missing target column for training: {target_column}")

    X = df.drop(columns=[target_column])
    y = df[target_column].copy()
    return X, y


def prepare_time_based_train_val_test_split(
    df: pd.DataFrame,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    time_column: str = TIME_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Prepare X/y train, validation, and test splits for feature checks and training."""

    train_df, val_df, test_df = split_by_time_order(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        time_column=time_column,
        target_column=target_column,
    )
    X_train, y_train = separate_target(train_df, target_column=target_column)
    X_val, y_val = separate_target(val_df, target_column=target_column)
    X_test, y_test = separate_target(test_df, target_column=target_column)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def validate_experiment_artifact_paths(artifact_paths: dict[str, Path]) -> None:
    """Protect the persisted LightGBM baseline artifacts."""

    for name, path in artifact_paths.items():
        artifact_path = Path(path)
        artifact_name = artifact_path.name
        artifact_stem = artifact_path.stem

        if artifact_name in LEGACY_LIGHTGBM_ARTIFACT_NAMES or artifact_stem.endswith(
            "_v1"
        ):
            raise ValueError(
                f"Unsafe experiment artifact path for {name}: {artifact_path}. "
                "Candidate training must not write or target legacy LightGBM artifacts."
            )


def inspect_lightgbm_experiment_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    *,
    artifact_paths: dict[str, Path] | None = None,
    transformer: CatBoostFeatureTransformer | None = None,
) -> dict[str, Any]:
    """
    Exercise the CatBoost feature pipeline without training or writing artifacts.

    This function is intentionally in-memory and dry-run only. It exists to make
    the future training pipeline testable before model training is enabled.
    """

    selected_artifact_paths = artifact_paths or LIGHTGBM_EXPERIMENT_ARTIFACT_PATHS
    validate_experiment_artifact_paths(selected_artifact_paths)
    _validate_xy_lengths(X_train, y_train, "train")
    _validate_xy_lengths(X_val, y_val, "val")

    if X_test is not None and y_test is not None:
        _validate_xy_lengths(X_test, y_test, "test")

    feature_transformer = transformer or CatBoostFeatureTransformer()
    X_train_transformed = feature_transformer.fit_transform(X_train)
    X_val_transformed = feature_transformer.transform(X_val)
    X_test_transformed = (
        feature_transformer.transform(X_test) if X_test is not None else None
    )

    summary: dict[str, Any] = {
        "feature_engineering_version": "catboost_features",
        "transformer_class": feature_transformer.__class__.__name__,
        "train_shape": tuple(X_train_transformed.shape),
        "val_shape": tuple(X_val_transformed.shape),
        "feature_count": len(feature_transformer.feature_names_),
        "feature_names": list(feature_transformer.feature_names_),
        "artifact_paths": {
            name: str(path) for name, path in sorted(selected_artifact_paths.items())
        },
        "would_write_artifacts": False,
    }

    if X_test_transformed is not None:
        summary["test_shape"] = tuple(X_test_transformed.shape)

    return summary


def run_lightgbm_experiment(
    *,
    transaction_path: str | Path = DEFAULT_TRANSACTION_PATH,
    identity_path: str | Path = DEFAULT_IDENTITY_PATH,
    artifact_paths: dict[str, Path] | None = None,
    write_artifacts: bool = False,
    target_recall: float = 0.95,
) -> dict[str, Any]:
    """
    Train a LightGBM candidate on the chronological splits.

    Artifacts are not written unless ``write_artifacts=True``. When writing is
    enabled, only explicit experiment artifact paths are allowed.
    """

    selected_artifact_paths = artifact_paths or LIGHTGBM_EXPERIMENT_ARTIFACT_PATHS
    validate_experiment_artifact_paths(selected_artifact_paths)
    if write_artifacts:
        scratch_root = (PROJECT_ROOT / "tmp").resolve()
        if artifact_paths is None or any(
            not Path(path).resolve().is_relative_to(scratch_root)
            for path in selected_artifact_paths.values()
        ):
            raise ValueError(
                "Historical LightGBM experiments require explicit output paths under tmp/."
            )
        if any(path.exists() for path in selected_artifact_paths.values()):
            raise FileExistsError("Choose a fresh output directory for the experiment.")

    merged = load_transaction_identity_dataset(
        transaction_path=transaction_path,
        identity_path=identity_path,
    )
    splits = prepare_time_based_train_val_test_split(merged)

    transformer = CatBoostFeatureTransformer()
    X_train_transformed = transformer.fit_transform(splits["X_train"])
    X_val_transformed = transformer.transform(splits["X_val"])
    X_test_transformed = transformer.transform(splits["X_test"])

    categorical_cols = [
        col
        for col in transformer.categorical_columns_
        if col in X_train_transformed.columns
    ]
    validate_feature_columns_match(
        X_train_transformed, X_val_transformed, X_test_transformed
    )
    X_train_transformed, X_val_transformed, X_test_transformed = (
        align_categorical_features_for_lightgbm(
            X_train=X_train_transformed,
            X_val=X_val_transformed,
            X_test=X_test_transformed,
            categorical_cols=categorical_cols,
        )
    )
    model, val_proba = fit_lightgbm_candidate(
        X_train=X_train_transformed,
        y_train=splits["y_train"],
        X_val=X_val_transformed,
        y_val=splits["y_val"],
        categorical_cols=categorical_cols,
    )
    test_proba = model.predict_proba(X_test_transformed)[:, 1]

    threshold = float(
        find_optimal_threshold(
            y_true=splits["y_val"].to_numpy(),
            y_proba=np.asarray(val_proba),
            target_recall=target_recall,
        )
    )
    validation_metrics = evaluate_candidate_predictions(
        y_true=splits["y_val"],
        y_proba=val_proba,
        threshold=threshold,
    )
    test_metrics = evaluate_candidate_predictions(
        y_true=splits["y_test"],
        y_proba=test_proba,
        threshold=threshold,
    )
    threshold_selection = select_candidate_operating_threshold(
        y_true=splits["y_val"],
        y_proba=val_proba,
    )
    validation_threshold_comparison = threshold_selection[
        "threshold_comparison"
    ].to_dict(orient="records")
    test_threshold_comparison = evaluate_candidate_thresholds(
        y_true=splits["y_test"],
        y_proba=test_proba,
    ).to_dict(orient="records")

    summary: dict[str, Any] = {
        "feature_engineering_version": "catboost_features",
        "model_version": "lightgbm_feature_experiment",
        "model_type": "lightgbm",
        "transformer_class": transformer.__class__.__name__,
        "train_shape": tuple(X_train_transformed.shape),
        "val_shape": tuple(X_val_transformed.shape),
        "test_shape": tuple(X_test_transformed.shape),
        "feature_count": len(transformer.feature_names_),
        "feature_names": list(transformer.feature_names_),
        "numeric_feature_count": len(
            X_train_transformed.select_dtypes(include=["number", "bool"]).columns
        ),
        "categorical_feature_count": len(categorical_cols),
        "train_val_test_feature_columns_match": True,
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "threshold_selection": {
            "recommended_threshold": threshold_selection["recommended_threshold"],
            "selection_rule": threshold_selection["selection_rule"],
            "min_recall": threshold_selection["min_recall"],
            "max_alert_rate": threshold_selection["max_alert_rate"],
            "recommended_metrics": threshold_selection["recommended_metrics"],
        },
        "validation_threshold_comparison": validation_threshold_comparison,
        "test_threshold_comparison": test_threshold_comparison,
        "artifact_paths": {
            name: str(path) for name, path in sorted(selected_artifact_paths.items())
        },
        "would_write_artifacts": write_artifacts,
        "artifacts_written": False,
    }

    if write_artifacts:
        _write_experiment_artifacts(
            model=model,
            transformer=transformer,
            threshold=threshold,
            summary=summary,
            artifact_paths=selected_artifact_paths,
        )
        summary["artifacts_written"] = True

    return summary


def validate_feature_columns_match(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    """Ensure train/validation/test model matrices have identical columns."""

    train_columns = list(X_train.columns)
    mismatches = {
        "validation": list(X_val.columns),
        "test": list(X_test.columns),
    }
    for split_name, columns in mismatches.items():
        if columns != train_columns:
            raise ValueError(
                f"{split_name} feature columns do not match train columns."
            )


def align_categorical_features_for_lightgbm(
    *,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Align categorical dtypes across train/validation/test before LightGBM.

    CatBoostFeatureTransformer maps unknown validation/test categories to
    ``__UNKNOWN__``. This function gives all splits the same pandas
    CategoricalDtype so LightGBM receives matching categorical metadata.
    """

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    for col in categorical_cols:
        if col not in X_train.columns:
            continue
        categories = pd.Index(
            pd.concat(
                [
                    X_train[col].astype("string"),
                    X_val[col].astype("string"),
                    X_test[col].astype("string"),
                ],
                ignore_index=True,
            )
            .dropna()
            .unique()
        ).sort_values()
        dtype = CategoricalDtype(categories=categories.tolist())
        X_train[col] = X_train[col].astype("string").astype(dtype)
        X_val[col] = X_val[col].astype("string").astype(dtype)
        X_test[col] = X_test[col].astype("string").astype(dtype)

    return X_train, X_val, X_test


def evaluate_candidate_predictions(
    y_true: pd.Series,
    y_proba: Any,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary-classification metrics including PR-AUC."""

    y_proba_array = np.asarray(y_proba)
    y_pred = (y_proba_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba_array)),
        "pr_auc": float(average_precision_score(y_true, y_proba_array)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "alert_rate": float((tp + fp) / len(y_true)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "threshold": float(threshold),
    }


def _validate_xy_lengths(X: pd.DataFrame, y: pd.Series, split_name: str) -> None:
    if len(X) != len(y):
        raise ValueError(
            f"X_{split_name} and y_{split_name} length mismatch: {len(X)} != {len(y)}"
        )


def _validate_split_ratios(
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> None:
    ratios = [train_ratio, val_ratio, test_ratio]
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("Chronological split ratios must all be positive.")

    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Chronological split ratios must sum to 1.0.")


def _write_experiment_artifacts(
    *,
    model: Any,
    transformer: CatBoostFeatureTransformer,
    threshold: float,
    summary: dict[str, Any],
    artifact_paths: dict[str, Path],
) -> None:
    validate_experiment_artifact_paths(artifact_paths)
    for path in artifact_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, artifact_paths["model"])
    joblib.dump(transformer, artifact_paths["transformer"])
    artifact_paths["feature_columns"].write_text(
        json.dumps(transformer.feature_names_, indent=2),
        encoding="utf-8",
    )
    artifact_paths["threshold"].write_text(
        json.dumps({"threshold": threshold}, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "model_version": summary["model_version"],
        "feature_engineering_version": summary["feature_engineering_version"],
        "model_type": summary["model_type"],
        "n_features": summary["feature_count"],
        "threshold": threshold,
        "validation_metrics": summary["validation_metrics"],
        "test_metrics": summary["test_metrics"],
        "best_iteration": getattr(model, "best_iteration_", None),
    }
    artifact_paths["metadata"].write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
