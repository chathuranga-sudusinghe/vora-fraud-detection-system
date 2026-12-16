from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from fraud_detection.experiments.catboost_tuning import (
    _build_catboost_pool,
    _catboost_params,
    get_catboost_availability,
)
from fraud_detection.features.catboost_features import CatBoostFeatureTransformer
from fraud_detection.paths import workspace_root
from fraud_detection.serving.model_bundles import (
    CATBOOST_BUNDLE_DIR,
    CATBOOST_BUNDLE_FILES,
    LEGACY_CATBOOST_MODEL_VERSION,
    LEGACY_MODEL_DIR,
)
from fraud_detection.training.catboost_training import (
    DEFAULT_IDENTITY_PATH,
    DEFAULT_TRANSACTION_PATH,
    LEGACY_LIGHTGBM_ARTIFACT_NAMES,
    align_categorical_features_for_lightgbm,
    evaluate_candidate_predictions,
    load_transaction_identity_dataset,
    prepare_time_based_train_val_test_split,
    validate_feature_columns_match,
    validate_experiment_artifact_paths,
)

PROJECT_ROOT = workspace_root()
EXPECTED_CATBOOST_FEATURE_COUNT = 831
CATBOOST_BUNDLE_THRESHOLD = 0.10

CATBOOST_ARTIFACT_PATHS = {
    name: PROJECT_ROOT / CATBOOST_BUNDLE_DIR / filename
    for name, filename in CATBOOST_BUNDLE_FILES.items()
}


def create_catboost_bundle(
    *,
    transaction_path: str | Path = DEFAULT_TRANSACTION_PATH,
    identity_path: str | Path = DEFAULT_IDENTITY_PATH,
    artifact_paths: dict[str, Path] | None = None,
    write_artifacts: bool = False,
    overwrite_existing: bool = False,
    expected_feature_count: int = EXPECTED_CATBOOST_FEATURE_COUNT,
    threshold: float = CATBOOST_BUNDLE_THRESHOLD,
    device: str = "GPU",
) -> dict[str, Any]:
    """
    Train the validated CatBoost candidate and optionally write artifacts.

    Artifact writing is disabled by default. When enabled, use one complete
    bundle layout. Existing files require explicit overwrite approval.
    """

    if write_artifacts and artifact_paths is None:
        raise ValueError(
            "Specify explicit candidate paths when writing a CatBoost bundle."
        )
    selected_artifact_paths = artifact_paths or CATBOOST_ARTIFACT_PATHS
    canonical_bundle = {
        name: Path(path).name for name, path in selected_artifact_paths.items()
    } == CATBOOST_BUNDLE_FILES
    validate_catboost_bundle_paths(
        selected_artifact_paths,
        write_artifacts=write_artifacts,
        overwrite_existing=overwrite_existing,
    )
    if abs(threshold - CATBOOST_BUNDLE_THRESHOLD) > 1e-12:
        raise ValueError(
            f"CatBoost bundle creation requires threshold "
            f"{CATBOOST_BUNDLE_THRESHOLD:.2f}; received {threshold:.2f}."
        )

    merged = load_transaction_identity_dataset(
        transaction_path=transaction_path,
        identity_path=identity_path,
    )
    splits = prepare_time_based_train_val_test_split(merged)

    transformer = CatBoostFeatureTransformer()
    X_train_transformed = transformer.fit_transform(splits["X_train"])
    X_val_transformed = transformer.transform(splits["X_val"])
    X_test_transformed = transformer.transform(splits["X_test"])
    validate_feature_columns_match(X_train_transformed, X_val_transformed, X_test_transformed)

    feature_count = len(transformer.feature_names_)
    if feature_count != expected_feature_count:
        raise ValueError(
            f"Expected {expected_feature_count} CatBoost features, "
            f"but CatBoostFeatureTransformer produced {feature_count}."
        )

    categorical_cols = [
        col for col in transformer.categorical_columns_ if col in X_train_transformed.columns
    ]
    X_train_transformed, X_val_transformed, X_test_transformed = align_categorical_features_for_lightgbm(
        X_train=X_train_transformed,
        X_val=X_val_transformed,
        X_test=X_test_transformed,
        categorical_cols=categorical_cols,
    )
    train_result = train_catboost_default_candidate(
        X_train=X_train_transformed,
        y_train=splits["y_train"],
        X_val=X_val_transformed,
        y_val=splits["y_val"],
        X_test=X_test_transformed,
        y_test=splits["y_test"],
        categorical_cols=categorical_cols,
        device=device,
    )

    validation_metrics = evaluate_candidate_predictions(
        y_true=splits["y_val"],
        y_proba=train_result["val_proba"],
        threshold=threshold,
    )
    test_metrics = evaluate_candidate_predictions(
        y_true=splits["y_test"],
        y_proba=train_result["test_proba"],
        threshold=threshold,
    )

    run_time = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model_version = (
        f"catboost-{run_time}-{uuid4().hex[:8]}"
        if canonical_bundle
        else LEGACY_CATBOOST_MODEL_VERSION
    )
    summary = {
        "model_version": model_version,
        "model_family": "catboost",
        "candidate": "catboost_default",
        "feature_engineering_version": (
            "catboost_features" if canonical_bundle else "feature_engineering_v2"
        ),
        "transformer_class": transformer.__class__.__name__,
        "feature_count": feature_count,
        "categorical_feature_count": len(categorical_cols),
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "execution_device": train_result["execution_device"],
        "catboost_params": train_result["params"],
        "artifact_paths": {
            name: str(path) for name, path in sorted(selected_artifact_paths.items())
        },
        "would_write_artifacts": write_artifacts,
        "overwrite_existing": overwrite_existing,
        "artifacts_written": False,
    }
    if write_artifacts:
        write_catboost_bundle(
            model=train_result["model"],
            transformer=transformer,
            summary=summary,
            artifact_paths=selected_artifact_paths,
        )
        summary["artifacts_written"] = True

    return summary


def validate_catboost_bundle_paths(
    artifact_paths: dict[str, Path],
    *,
    write_artifacts: bool,
    overwrite_existing: bool,
) -> None:
    """Validate artifact paths before writing a CatBoost bundle."""

    required_keys = set(CATBOOST_ARTIFACT_PATHS)
    missing = sorted(required_keys - set(artifact_paths))
    if missing:
        raise ValueError(f"Missing required CatBoost artifact paths: {missing}")

    validate_experiment_artifact_paths(artifact_paths)
    canonical_names = {
        name: Path(path).name for name, path in artifact_paths.items()
    } == CATBOOST_BUNDLE_FILES
    serving_roots = (
        (PROJECT_ROOT / CATBOOST_BUNDLE_DIR.parent).resolve(),
        (PROJECT_ROOT / LEGACY_MODEL_DIR).resolve(),
    )
    for name, path in artifact_paths.items():
        artifact_path = Path(path)
        if write_artifacts and any(
            artifact_path.resolve().is_relative_to(root) for root in serving_roots
        ):
            raise ValueError(
                f"Write candidate bundles outside serving directories: {artifact_path}"
            )
        if artifact_path.name in LEGACY_LIGHTGBM_ARTIFACT_NAMES or artifact_path.stem.endswith(
            "_v1"
        ):
            raise ValueError(
                f"Unsafe CatBoost artifact path for {name}: {artifact_path}"
            )
        if not canonical_names and "_v2" not in artifact_path.stem:
            raise ValueError(
                f"CatBoost artifact path for {name} must use the complete bundle layout "
                "or use legacy CatBoost filenames: "
                f"{artifact_path}"
            )

    if write_artifacts and not overwrite_existing:
        existing = [
            str(path) for path in artifact_paths.values() if Path(path).exists()
        ]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing bundle files; choose a new output directory: {existing}"
            )


def train_catboost_default_candidate(
    *,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    categorical_cols: list[str],
    device: str,
) -> dict[str, Any]:
    """Train the legacy CatBoost configuration on the selected device."""

    if device not in {"CPU", "GPU"}:
        raise ValueError(f"Unsupported CatBoost device: {device}")
    availability = get_catboost_availability()
    if not availability["available"]:
        raise RuntimeError(f"CatBoost is not available: {availability['reason']}")

    return _fit_catboost_default_candidate(
        params=_catboost_params({}, task_type=device),
        execution_device=device,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        categorical_cols=categorical_cols,
    )


def _fit_catboost_default_candidate(
    *,
    params: dict[str, Any],
    execution_device: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    categorical_cols: list[str],
) -> dict[str, Any]:
    from catboost import CatBoostClassifier

    train_pool = _build_catboost_pool(X_train, y_train, categorical_cols)
    val_pool = _build_catboost_pool(X_val, y_val, categorical_cols)
    test_pool = _build_catboost_pool(X_test, y_test, categorical_cols)
    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    return {
        "model": model,
        "execution_device": execution_device,
        "params": params,
        "val_proba": model.predict_proba(val_pool)[:, 1],
        "test_proba": model.predict_proba(test_pool)[:, 1],
    }


def write_catboost_bundle(
    *,
    model: Any,
    transformer: CatBoostFeatureTransformer,
    summary: dict[str, Any],
    artifact_paths: dict[str, Path],
) -> None:
    """Write the validated CatBoost bundle."""

    for path in artifact_paths.values():
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, artifact_paths["model"])
    joblib.dump(transformer, artifact_paths["transformer"])
    artifact_paths["feature_columns"].write_text(
        json.dumps(transformer.feature_names_, indent=2),
        encoding="utf-8",
    )
    artifact_paths["threshold"].write_text(
        json.dumps({"threshold": summary["threshold"]}, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "model_version": summary["model_version"],
        "model_family": summary["model_family"],
        "candidate": summary["candidate"],
        "feature_engineering_version": summary["feature_engineering_version"],
        "n_features": summary["feature_count"],
        "threshold": summary["threshold"],
        "validation_metrics": summary["validation_metrics"],
        "test_metrics": summary["test_metrics"],
        "execution_device": summary["execution_device"],
        "catboost_params": summary["catboost_params"],
        "best_iteration": getattr(model, "best_iteration_", None),
    }
    artifact_paths["metadata"].write_text(
        json.dumps(to_json_safe(metadata), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    evaluation_report = {
        "validation_metrics": summary["validation_metrics"],
        "test_metrics": summary["test_metrics"],
    }
    artifact_paths["evaluation_report"].write_text(
        json.dumps(to_json_safe(evaluation_report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a CatBoost bundle using the legacy training methodology."
    )
    parser.add_argument("--device", choices=("GPU", "CPU"), required=True)
    parser.add_argument(
        "--write-artifacts",
        action="store_true",
        help="Write the bundle. Omit this flag for training without bundle writes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Fresh candidate directory under the repository's tmp/. Required to write the bundle.",
    )
    parser.add_argument(
        "--confirm-test-evaluation",
        action="store_true",
        required=True,
        help="Confirm the Owner's decision to evaluate the historical Test split for this run.",
    )
    args = parser.parse_args()
    if args.write_artifacts and args.output_dir is None:
        parser.error("--write-artifacts requires --output-dir")
    if args.output_dir is not None:
        scratch_root = PROJECT_ROOT / "tmp"
        output_dir = args.output_dir.resolve()
        if (
            scratch_root.is_symlink()
            or not output_dir.is_relative_to(scratch_root.resolve())
            or output_dir == scratch_root.resolve()
        ):
            parser.error("--output-dir must be a directory under the repository's tmp/")
        args.output_dir = output_dir
    return args


def main() -> int:
    args = parse_args()
    artifact_paths = None
    if args.output_dir is not None:
        artifact_paths = {
            name: args.output_dir / path.name
            for name, path in CATBOOST_ARTIFACT_PATHS.items()
        }
    summary = create_catboost_bundle(
        artifact_paths=artifact_paths,
        write_artifacts=args.write_artifacts,
        overwrite_existing=False,
        device=args.device,
    )
    print(json.dumps(to_json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
