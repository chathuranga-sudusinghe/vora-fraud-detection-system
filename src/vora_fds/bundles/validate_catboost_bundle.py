from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import tempfile
import zipfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from vora_fds.serving.model_bundles import (
    CATBOOST_BUNDLE_FILES,
    CATBOOST_RELEASE_TARGET,
    is_catboost_model_version,
)
from vora_fds.training.run_manifest import file_sha256

EXPECTED_FEATURE_COUNT = 831
EXPECTED_THRESHOLD = 0.10

REQUIRED_ARTIFACT_FILES = set(CATBOOST_BUNDLE_FILES.values())


def validate_catboost_bundle(artifact_zip: str | Path) -> dict[str, Any]:
    """Validate a CatBoost bundle archive."""

    zip_path = Path(artifact_zip)
    if not zip_path.exists():
        raise FileNotFoundError(f"Artifact zip does not exist: {zip_path}")
    if not zip_path.is_file():
        raise FileNotFoundError(f"Artifact zip is not a file: {zip_path}")

    with zipfile.ZipFile(zip_path) as artifact_archive:
        archive_names = set(artifact_archive.namelist())
        missing_files = sorted(REQUIRED_ARTIFACT_FILES - archive_names)
        if missing_files:
            raise ValueError(f"Artifact zip is missing required files: {missing_files}")
        result = _validate_bundle_metadata(
            CATBOOST_BUNDLE_FILES, lambda name: _read_json(artifact_archive, name)
        )
        _load_joblib_member(artifact_archive, CATBOOST_BUNDLE_FILES["model"])
        _load_joblib_member(artifact_archive, CATBOOST_BUNDLE_FILES["transformer"])
        return {"artifact_zip": str(zip_path), **result}


def validate_catboost_bundle_directory(artifact_dir: str | Path) -> dict[str, Any]:
    """Verify a trusted, newly generated bundle and its serialized feature order."""
    directory = Path(artifact_dir)
    if not directory.is_dir():
        raise ValueError(f"Bundle directory does not exist: {directory}")
    paths = {name: directory / name for name in CATBOOST_BUNDLE_FILES.values()}
    invalid = [
        name for name, path in paths.items() if path.is_symlink() or not path.is_file()
    ]
    if invalid:
        raise ValueError(f"Bundle requires regular files: {sorted(invalid)}")

    def read_json(name: str) -> Any:
        return json.loads(paths[name].read_text(encoding="utf-8"))

    result = _validate_bundle_metadata(
        CATBOOST_BUNDLE_FILES, read_json, allow_pending_test=True
    )
    if result["model_version"].startswith("catboost-"):
        _validate_candidate_manifest(
            directory,
            paths,
            read_json(CATBOOST_BUNDLE_FILES["metadata"]),
            read_json(CATBOOST_BUNDLE_FILES["evaluation_report"]),
            pending_test=result.get("test_evaluation_status") == "pending",
        )
    columns = read_json(CATBOOST_BUNDLE_FILES["feature_columns"])
    transformer = _load_joblib_path(paths[CATBOOST_BUNDLE_FILES["transformer"]])
    model = _load_joblib_path(paths[CATBOOST_BUNDLE_FILES["model"]])
    if getattr(transformer, "feature_names_", None) != columns:
        raise ValueError(
            "CatBoost transformer feature order differs from feature_columns.json"
        )
    if getattr(model, "feature_names_", None) != columns:
        raise ValueError(
            "CatBoost model feature order differs from feature_columns.json"
        )
    return {"artifact_dir": str(directory), **result}


def _validate_candidate_manifest(
    directory: Path,
    paths: dict[str, Path],
    metadata: dict[str, Any],
    report: dict[str, Any],
    *,
    pending_test: bool,
) -> None:
    """Check that the manifest, metadata, report and files agree with each other."""
    model_version = metadata["model_version"]
    if (
        model_version.startswith(f"catboost-{CATBOOST_RELEASE_TARGET}-")
        and report.get("model_version") != model_version
    ):
        raise ValueError("CatBoost evaluation report must identify the model version.")
    path = directory / "manifest.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("CatBoost candidate requires a regular manifest.json.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("CatBoost candidate manifest must be an object.")
    source_revision = manifest.get("git_sha")
    outputs = manifest.get("outputs")
    metrics = manifest.get("metrics")
    if (
        manifest.get("stage") != "catboost_candidate_training"
        or not isinstance(source_revision, str)
        or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", source_revision)
        or not isinstance(outputs, dict)
        or outputs.get("model_version") != model_version
        or manifest.get("run_id") != model_version
        or not _is_utc_timestamp(manifest.get("created_utc"))
        or not isinstance(metrics, dict)
        or (metrics.get("test_evaluation_status") == "pending") != pending_test
        or (pending_test and "test_metrics" in metrics)
        or (not pending_test and not isinstance(metrics.get("test_metrics"), dict))
    ):
        raise ValueError(
            "CatBoost candidate manifest does not match the bundle metadata."
        )
    if metrics != report or any(
        metadata.get(name) != value for name, value in report.items()
    ):
        raise ValueError("CatBoost manifest, metadata, and report metrics must agree.")
    _validate_candidate_metrics(report["validation_metrics"])
    inputs: Any = manifest.get("inputs")
    _validate_candidate_inputs(inputs)
    if metadata.get("execution_device") != inputs["execution_device"]:
        raise ValueError("CatBoost manifest and metadata must agree on the device.")
    checksums = outputs.get("bundle_sha256")
    if not isinstance(checksums, dict) or set(checksums) != set(paths):
        raise ValueError("CatBoost candidate manifest must checksum all bundle files.")
    for name, artifact in paths.items():
        with artifact.open("rb") as source:
            if file_sha256(source) != checksums[name]:
                raise ValueError(f"CatBoost candidate checksum does not match {name}.")


def _validate_candidate_metrics(metrics: dict[str, Any]) -> None:
    for name in ("roc_auc", "pr_auc", "precision", "recall", "f1_score", "alert_rate"):
        value: Any = metrics.get(name)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"CatBoost Validation metrics require {name} from 0 to 1.")
    counts = metrics.get("confusion_matrix")
    if (
        not isinstance(counts, dict)
        or set(counts) != {"tn", "fp", "fn", "tp"}
        or any(type(count) is not int or count < 0 for count in counts.values())
    ):
        raise ValueError("CatBoost Validation metrics require a confusion matrix.")
    threshold = _require_number(metrics, "validation_metrics", "threshold")
    _validate_expected_threshold(threshold, "validation_metrics")


def _is_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        offset = datetime.fromisoformat(value).utcoffset()
    except ValueError:
        return False
    return offset is not None and not offset


def _validate_candidate_inputs(inputs: Any) -> None:
    if (
        not isinstance(inputs, dict)
        or inputs.get("release_target") != CATBOOST_RELEASE_TARGET
    ):
        raise ValueError(
            "CatBoost candidate manifest must identify the v0.5.0 release target."
        )
    if inputs.get("execution_device") not in ("CPU", "GPU"):
        raise ValueError(
            "CatBoost candidate manifest must identify the execution device."
        )
    train = _validate_split_record(inputs.get("train"), "Train")
    validation = _validate_split_record(inputs.get("validation"), "Validation")
    if train["path"] == validation["path"] or train["sha256"] == validation["sha256"]:
        raise ValueError(
            "CatBoost manifest must identify distinct Train and Validation inputs."
        )
    if train["last_transaction_dt"] >= validation["first_transaction_dt"]:
        raise ValueError(
            "CatBoost manifest must record Train timestamps before Validation."
        )

    versions = inputs.get("dependency_versions")
    required_packages = {
        "python",
        "catboost",
        "joblib",
        "numpy",
        "pandas",
        "scikit-learn",
    }
    if any(
        Path(split["path"]).suffix.lower() == ".parquet"
        for split in (train, validation)
    ):
        required_packages.add("pyarrow")
    if not isinstance(versions, dict) or any(
        not isinstance(versions.get(package), str) or not versions[package].strip()
        for package in required_packages
    ):
        raise ValueError(
            "CatBoost candidate manifest is missing required dependency versions."
        )


def _validate_split_record(record: Any, role: str) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError(
            f"CatBoost candidate manifest must contain a {role} split record."
        )
    name = record.get("path")
    if (
        not isinstance(name, str)
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or Path(name).suffix.lower() not in {".csv", ".parquet"}
    ):
        raise ValueError(
            f"CatBoost manifest requires a repository-relative {role} split path."
        )
    digest = record.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"CatBoost manifest requires a valid {role} SHA-256.")
    rows = record.get("rows")
    if type(rows) is not int or rows < 1:
        raise ValueError(f"CatBoost manifest requires a positive {role} row count.")
    first: Any = record.get("first_transaction_dt")
    last: Any = record.get("last_transaction_dt")
    if any(
        type(value) not in (int, float) or not math.isfinite(value)
        for value in (first, last)
    ):
        raise ValueError(f"CatBoost manifest requires finite {role} timestamp bounds.")
    if first > last:
        raise ValueError(f"CatBoost manifest has reversed {role} timestamp bounds.")
    return record


def _validate_bundle_metadata(
    filenames: dict[str, str],
    read_json: Callable[[str], Any],
    *,
    allow_pending_test: bool = False,
) -> dict[str, Any]:
    feature_name = filenames["feature_columns"]
    feature_columns = read_json(feature_name)
    if not isinstance(feature_columns, list):
        raise ValueError(f"{feature_name} must contain an ordered list")
    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"{feature_name} must contain exactly "
            f"{EXPECTED_FEATURE_COUNT} ordered features; found {len(feature_columns)}"
        )
    if any(not isinstance(col, str) or not col for col in feature_columns) or len(
        set(feature_columns)
    ) != len(feature_columns):
        raise ValueError(f"{feature_name} must contain unique, nonempty feature names")

    threshold_name = filenames["threshold"]
    threshold = _require_number(read_json(threshold_name), threshold_name, "threshold")
    _validate_expected_threshold(threshold, threshold_name)

    metadata_name = filenames["metadata"]
    metadata = read_json(metadata_name)
    _validate_metadata(metadata, metadata_name)

    report_name = filenames["evaluation_report"]
    pending_test = _validate_evaluation_report(
        read_json(report_name), report_name, allow_pending_test=allow_pending_test
    )
    if pending_test != (metadata.get("test_evaluation_status") == "pending"):
        raise ValueError(
            "CatBoost metadata and report must agree on Test evaluation status."
        )
    if pending_test and (
        not metadata["model_version"].startswith("catboost-")
        or "test_metrics" in metadata
    ):
        raise ValueError(
            "CatBoost candidate metadata must leave Test evaluation pending."
        )

    result = {
        "feature_count": len(feature_columns),
        "threshold": threshold,
        "model_version": metadata["model_version"],
        "model_family": metadata["model_family"],
        "validated_files": sorted(filenames.values()),
    }
    if pending_test:
        result["test_evaluation_status"] = "pending"
    return result


def _read_json(artifact_archive: zipfile.ZipFile, member_name: str) -> Any:
    with artifact_archive.open(member_name) as member_file:
        return json.load(member_file)


def _require_number(payload: Any, source_name: str, field_name: str) -> float:
    if not isinstance(payload, dict):
        raise ValueError(f"{source_name} must contain a JSON object")
    value = payload.get(field_name)
    if not isinstance(value, (int, float)):
        raise ValueError(f"{source_name} must contain numeric {field_name}")
    return float(value)


def _validate_expected_threshold(value: float, source_name: str) -> None:
    if not math.isfinite(value) or abs(value - EXPECTED_THRESHOLD) > 1e-12:
        raise ValueError(
            f"{source_name} must contain threshold {EXPECTED_THRESHOLD:.2f}; "
            f"found {value:.2f}"
        )


def _validate_metadata(metadata: Any, source_name: str) -> None:
    if not isinstance(metadata, dict):
        raise ValueError(f"{source_name} must contain a JSON object")
    if not is_catboost_model_version(metadata.get("model_version")):
        raise ValueError(f"{source_name} has an invalid model_version")

    expected_metadata = {
        "model_family": "catboost",
        "n_features": EXPECTED_FEATURE_COUNT,
        "threshold": EXPECTED_THRESHOLD,
    }
    for field_name, expected_value in expected_metadata.items():
        if field_name not in metadata:
            raise ValueError(f"{source_name} is missing {field_name}")
        actual_value = metadata[field_name]
        if isinstance(expected_value, float):
            if not isinstance(actual_value, (int, float)):
                raise ValueError(f"{source_name} {field_name} must be numeric")
            if (
                not math.isfinite(actual_value)
                or abs(float(actual_value) - expected_value) > 1e-12
            ):
                raise ValueError(
                    f"{source_name} {field_name} must be "
                    f"{expected_value:.2f}; found {float(actual_value):.2f}"
                )
        elif actual_value != expected_value:
            raise ValueError(
                f"{source_name} {field_name} must be "
                f"{expected_value!r}; found {actual_value!r}"
            )


def _validate_evaluation_report(
    evaluation_report: Any, source_name: str, *, allow_pending_test: bool
) -> bool:
    if not isinstance(evaluation_report, dict):
        raise ValueError(f"{source_name} must contain a JSON object")
    if evaluation_report.get("test_evaluation_status") == "pending":
        if not allow_pending_test:
            raise ValueError(
                "Use the candidate directory validator while Test is pending."
            )
        if not isinstance(evaluation_report.get("validation_metrics"), dict):
            raise ValueError(
                f"{source_name} must contain validation_metrics as an object"
            )
        if "test_metrics" in evaluation_report:
            raise ValueError(
                f"{source_name} cannot contain test_metrics while Test is pending"
            )
        return True
    for field_name in ("validation_metrics", "test_metrics"):
        if field_name not in evaluation_report:
            raise ValueError(f"{source_name} is missing {field_name}")
        if not isinstance(evaluation_report[field_name], dict):
            raise ValueError(f"{source_name} {field_name} must be an object")

    return False


def _load_joblib_member(artifact_archive: zipfile.ZipFile, member_name: str) -> Any:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / member_name
        with artifact_archive.open(member_name) as source_file:
            temp_path.write_bytes(source_file.read())
        try:
            return _load_joblib_path(temp_path)
        except Exception as exc:
            raise ValueError(
                f"Unable to load {member_name} with joblib: {exc}"
            ) from exc


def _load_joblib_path(path: Path) -> Any:
    if sys.platform != "win32":
        return joblib.load(path)

    original_posix_path = pathlib.PosixPath
    # Load older bundles that contain POSIX paths on Windows.
    pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc]
    try:
        return joblib.load(path)
    finally:
        pathlib.PosixPath = original_posix_path  # type: ignore[misc]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate an Owner-approved CatBoost bundle directory or archive."
    )
    bundle = parser.add_mutually_exclusive_group(required=True)
    bundle.add_argument(
        "--artifact-zip",
        help="Path to a CatBoost bundle zip.",
    )
    bundle.add_argument(
        "--artifact-dir", help="Path to a newly generated CatBoost bundle directory."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = (
        validate_catboost_bundle_directory(args.artifact_dir)
        if args.artifact_dir is not None
        else validate_catboost_bundle(args.artifact_zip)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
