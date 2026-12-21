"""Build a CatBoost rollback candidate from approved Train and Validation inputs."""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import joblib
import pandas as pd

from vora_fds.experiments.catboost_tuning import (
    _build_catboost_pool,
    _catboost_params,
    get_catboost_availability,
)
from vora_fds.features.catboost_features import CatBoostFeatureTransformer
from vora_fds.paths import (
    LAKEHOUSE_SPLITS_DIR,
    resolve_pipeline_input,
    workspace_root,
)
from vora_fds.serving.model_bundles import (
    CATBOOST_BUNDLE_DIR,
    CATBOOST_BUNDLE_FILES,
    CATBOOST_RELEASE_TARGET,
)
from vora_fds.serving.predict_catboost import (
    EXPECTED_FEATURE_COUNT,
    EXPECTED_THRESHOLD,
)
from vora_fds.training.catboost_training import (
    TIME_COLUMN,
    evaluate_candidate_predictions,
    load_catboost_candidate_split,
    publish_directory,
    separate_target,
    sort_by_transaction_time,
    validate_catboost_candidate_splits,
)
from vora_fds.training.run_manifest import (
    RunManifest,
    file_sha256,
    get_git_sha,
    write_manifest,
)

PROJECT_ROOT = workspace_root()
DEFAULT_SPLIT_RECORD = LAKEHOUSE_SPLITS_DIR / "catboost" / "split_record.json"
TEST_EVALUATION_STATUS = "pending"


def _candidate_directory(model_version: str) -> Path:
    directory = PROJECT_ROOT / CATBOOST_BUNDLE_DIR.parent / model_version
    if directory.resolve() != directory:
        raise ValueError(
            "CatBoost output under artifacts/models/ must not traverse symlinks."
        )
    return directory


def _clean_source_revision() -> str:
    source_path = PROJECT_ROOT / "src/vora_fds/bundles/create_catboost_bundle.py"
    if Path(__file__).resolve() != source_path:
        raise ValueError(
            "Run CatBoost candidate generation from the editable source checkout."
        )
    git_root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=PROJECT_ROOT, text=True
    ).rstrip("\n")
    if not git_root or Path(git_root).resolve() != PROJECT_ROOT:
        raise ValueError(
            "CatBoost candidate source must be at the Git repository root."
        )
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=PROJECT_ROOT,
        text=True,
    )
    if status.strip():
        raise ValueError("CatBoost candidate generation requires a clean Git checkout.")
    revision = get_git_sha(PROJECT_ROOT)
    if revision is None:
        raise ValueError("Unable to identify the CatBoost training source revision.")
    return revision


def _approved_sha256(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("Expected a 64-character approved SHA-256.")
    return value.lower()


def _dependency_versions(
    train_path: Path, validation_path: Path
) -> dict[str, str | None]:
    packages = ["catboost", "joblib", "numpy", "pandas", "scikit-learn"]
    if any(path.suffix.lower() == ".parquet" for path in (train_path, validation_path)):
        packages.append("pyarrow")
    versions: dict[str, str | None] = {
        package: version(package) for package in packages
    }
    versions["python"] = platform.python_version()
    try:
        versions["PyYAML"] = version("PyYAML")
    except PackageNotFoundError:
        versions["PyYAML"] = None
    return versions


def create_catboost_bundle(
    *,
    train_path: Path,
    train_sha256: str,
    validation_path: Path,
    validation_sha256: str,
    device: str,
) -> dict[str, Any]:
    """Write one candidate using explicitly prepared Train and Validation files."""
    if device not in {"CPU", "GPU"}:
        raise ValueError(f"Unsupported CatBoost device: {device}")
    created = datetime.now(UTC)
    model_version = (
        f"catboost-{CATBOOST_RELEASE_TARGET}-{created:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    )
    directory = _candidate_directory(model_version)
    if directory.exists():
        raise FileExistsError(f"Use a fresh CatBoost candidate directory: {directory}")
    revision = _clean_source_revision()
    train_path = resolve_pipeline_input(PROJECT_ROOT, LAKEHOUSE_SPLITS_DIR, train_path)
    validation_path = resolve_pipeline_input(
        PROJECT_ROOT, LAKEHOUSE_SPLITS_DIR, validation_path
    )
    train_sha256 = _approved_sha256(train_sha256)
    validation_sha256 = _approved_sha256(validation_sha256)
    if train_path.samefile(validation_path) or train_sha256 == validation_sha256:
        raise ValueError(
            "Train and Validation must be separate files with distinct checksums."
        )

    dependencies = _dependency_versions(train_path, validation_path)
    train, train_sha256 = load_catboost_candidate_split(train_path, train_sha256)
    validation, validation_sha256 = load_catboost_candidate_split(
        validation_path, validation_sha256
    )
    validate_catboost_candidate_splits(train, validation)
    X_train, y_train = separate_target(sort_by_transaction_time(train))
    X_val, y_val = separate_target(sort_by_transaction_time(validation))

    transformer = CatBoostFeatureTransformer()
    X_train_transformed = transformer.fit_transform(X_train)
    X_val_transformed = transformer.transform(X_val)
    columns = transformer.feature_names_
    if len(columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} CatBoost features; found {len(columns)}."
        )
    if (
        list(X_train_transformed.columns) != columns
        or list(X_val_transformed.columns) != columns
    ):
        raise ValueError(
            "Train and Validation feature order must match the CatBoost transformer."
        )

    categorical_cols = transformer.categorical_columns_
    train_result = train_catboost_default_candidate(
        X_train=X_train_transformed,
        y_train=y_train,
        X_val=X_val_transformed,
        y_val=y_val,
        categorical_cols=categorical_cols,
        device=device,
    )
    model = train_result["model"]
    if model.feature_names_ != columns:
        raise ValueError(
            "CatBoost model feature order must match the fitted transformer."
        )

    validation_metrics = evaluate_candidate_predictions(
        y_true=y_val, y_proba=train_result["val_proba"], threshold=EXPECTED_THRESHOLD
    )
    evaluation = {
        "model_version": model_version,
        "validation_metrics": validation_metrics,
        "test_evaluation_status": TEST_EVALUATION_STATUS,
    }
    metadata = {
        "model_family": "catboost",
        "candidate": "catboost_default",
        "feature_engineering_version": "catboost_features",
        "n_features": len(columns),
        "threshold": EXPECTED_THRESHOLD,
        **evaluation,
        "execution_device": device,
        "catboost_params": train_result["params"],
        "best_iteration": model.best_iteration_,
    }
    directory = _candidate_directory(model_version)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=directory.parent, prefix=f".{model_version}."
    ) as scratch:
        staging = Path(scratch)
        artifact_paths = {
            key: staging / name for key, name in CATBOOST_BUNDLE_FILES.items()
        }
        joblib.dump(model, artifact_paths["model"])
        joblib.dump(transformer, artifact_paths["transformer"])
        for key, payload in (
            ("feature_columns", columns),
            ("threshold", {"threshold": EXPECTED_THRESHOLD}),
            ("metadata", metadata),
            ("evaluation_report", evaluation),
        ):
            artifact_paths[key].write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )

        checksums = {}
        for path in artifact_paths.values():
            with path.open("rb") as artifact:
                checksums[path.name] = file_sha256(artifact)
        if _clean_source_revision() != revision:
            raise ValueError(
                "CatBoost training source revision changed during the run."
            )
        manifest = RunManifest(
            run_id=model_version,
            created_utc=created.isoformat(),
            git_sha=revision,
            stage="catboost_candidate_training",
            inputs={
                "release_target": CATBOOST_RELEASE_TARGET,
                "train": _split_record(train_path, train_sha256, X_train),
                "validation": _split_record(validation_path, validation_sha256, X_val),
                "dependency_versions": dependencies,
                "execution_device": device,
            },
            outputs={"model_version": model_version, "bundle_sha256": checksums},
            metrics=evaluation,
        )
        manifest_path = directory / write_manifest(manifest, staging).name
        publish_directory(staging, _candidate_directory(model_version))
    return {
        "model_version": model_version,
        "feature_count": len(columns),
        "threshold": EXPECTED_THRESHOLD,
        "test_evaluation_status": TEST_EVALUATION_STATUS,
        "manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
    }


def _split_record(path: Path, digest: str, features: pd.DataFrame) -> dict[str, Any]:
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": digest,
        "rows": len(features),
        "first_transaction_dt": features[TIME_COLUMN].iloc[0],
        "last_transaction_dt": features[TIME_COLUMN].iloc[-1],
    }


def train_catboost_default_candidate(
    *,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    categorical_cols: list[str],
    device: str,
) -> dict[str, Any]:
    """Fit the historical CatBoost configuration and score Validation."""
    availability = get_catboost_availability()
    if not availability["available"]:
        raise RuntimeError(f"CatBoost is not available: {availability['reason']}")
    from catboost import CatBoostClassifier

    params = _catboost_params({"allow_writing_files": False}, task_type=device)
    train_pool = _build_catboost_pool(X_train, y_train, categorical_cols)
    val_pool = _build_catboost_pool(X_val, y_val, categorical_cols)
    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    return {
        "model": model,
        "params": params,
        "val_proba": model.predict_proba(val_pool)[:, 1],
    }


def _default_split_inputs() -> dict[str, Path | str]:
    path = resolve_pipeline_input(
        PROJECT_ROOT, LAKEHOUSE_SPLITS_DIR, DEFAULT_SPLIT_RECORD
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise TypeError("Split record must be a JSON object.")

    inputs: dict[str, Path | str] = {}
    for role in ("train", "validation"):
        split = record.get(role)
        if not isinstance(split, dict):
            raise TypeError(f"Split record must contain a {role} object.")
        name, digest = split.get("path"), split.get("sha256")
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError(f"Split record {role} path must be repository-relative.")
        if not isinstance(digest, str):
            raise TypeError(f"Split record {role} must include a SHA-256 string.")
        inputs[f"{role}_path"] = Path(name)
        inputs[f"{role}_sha256"] = _approved_sha256(digest)
    return inputs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a v0.5.0 CatBoost bundle and save it under artifacts/models/.",
        epilog=f"By default, inputs and checksums come from {DEFAULT_SPLIT_RECORD}.",
    )
    parser.add_argument("--train-path", type=Path)
    parser.add_argument("--train-sha256", type=_approved_sha256)
    parser.add_argument("--validation-path", type=Path)
    parser.add_argument("--validation-sha256", type=_approved_sha256)
    parser.add_argument(
        "--device",
        choices=("CPU", "GPU"),
        default="GPU",
        help="Training device (default: GPU).",
    )
    args = parser.parse_args()
    inputs = {
        key: value
        for key, value in vars(args).items()
        if key != "device" and value is not None
    }
    if not inputs:
        try:
            inputs = _default_split_inputs()
        except (OSError, TypeError, ValueError, argparse.ArgumentTypeError) as error:
            parser.error(f"Unable to use {DEFAULT_SPLIT_RECORD}: {error}")
    elif len(inputs) != 4:
        parser.error(
            "Supply all four Train and Validation path and checksum options together."
        )
    summary = create_catboost_bundle(device=args.device, **inputs)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
