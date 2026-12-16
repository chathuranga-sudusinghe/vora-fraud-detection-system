from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib



from fraud_detection.serving.model_bundles import (
    CATBOOST_BUNDLE_FILES,
    LEGACY_CATBOOST_BUNDLE_FILES,
    is_catboost_model_version,
)

EXPECTED_FEATURE_COUNT = 831
EXPECTED_THRESHOLD = 0.10

REQUIRED_ARTIFACT_FILES = set(LEGACY_CATBOOST_BUNDLE_FILES.values())


def validate_catboost_bundle(artifact_zip: str | Path) -> dict[str, Any]:
    """Validate a current or legacy CatBoost bundle archive."""

    zip_path = Path(artifact_zip)
    if not zip_path.exists():
        raise FileNotFoundError(f"Artifact zip does not exist: {zip_path}")
    if not zip_path.is_file():
        raise FileNotFoundError(f"Artifact zip is not a file: {zip_path}")

    with zipfile.ZipFile(zip_path) as artifact_archive:
        archive_names = set(artifact_archive.namelist())
        filenames = LEGACY_CATBOOST_BUNDLE_FILES
        if archive_names.intersection(CATBOOST_BUNDLE_FILES.values()):
            filenames = CATBOOST_BUNDLE_FILES
        missing_files = sorted(set(filenames.values()) - archive_names)
        if missing_files:
            raise ValueError(f"Artifact zip is missing required files: {missing_files}")
        result = _validate_bundle_metadata(
            filenames, lambda name: _read_json(artifact_archive, name)
        )
        _load_joblib_member(artifact_archive, filenames["model"])
        _load_joblib_member(artifact_archive, filenames["transformer"])
        return {"artifact_zip": str(zip_path), **result}


def validate_catboost_bundle_directory(artifact_dir: str | Path) -> dict[str, Any]:
    """Verify a trusted, newly generated bundle and its serialized feature order."""
    directory = Path(artifact_dir)
    if not directory.is_dir():
        raise ValueError(f"Bundle directory does not exist: {directory}")
    paths = {name: directory / name for name in CATBOOST_BUNDLE_FILES.values()}
    invalid = [name for name, path in paths.items() if path.is_symlink() or not path.is_file()]
    if invalid:
        raise ValueError(f"Bundle requires regular files: {sorted(invalid)}")

    def read_json(name: str) -> Any:
        return json.loads(paths[name].read_text(encoding="utf-8"))

    result = _validate_bundle_metadata(CATBOOST_BUNDLE_FILES, read_json)
    columns = read_json(CATBOOST_BUNDLE_FILES["feature_columns"])
    transformer = _load_joblib_path(paths[CATBOOST_BUNDLE_FILES["transformer"]])
    model = _load_joblib_path(paths[CATBOOST_BUNDLE_FILES["model"]])
    if getattr(transformer, "feature_names_", None) != columns:
        raise ValueError("CatBoost transformer feature order differs from feature_columns.json")
    if getattr(model, "feature_names_", None) != columns:
        raise ValueError("CatBoost model feature order differs from feature_columns.json")
    return {"artifact_dir": str(directory), **result}


def _validate_bundle_metadata(
    filenames: dict[str, str], read_json: Callable[[str], Any]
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
    if any(not isinstance(col, str) or not col for col in feature_columns) or len(set(feature_columns)) != len(feature_columns):
        raise ValueError(f"{feature_name} must contain unique, nonempty feature names")

    threshold_name = filenames["threshold"]
    threshold = _require_number(read_json(threshold_name), threshold_name, "threshold")
    _validate_expected_threshold(threshold, threshold_name)

    metadata_name = filenames["metadata"]
    metadata = read_json(metadata_name)
    _validate_metadata(metadata, metadata_name)

    report_name = filenames["evaluation_report"]
    _validate_evaluation_report(read_json(report_name), report_name)

    return {
        "feature_count": len(feature_columns),
        "threshold": threshold,
        "model_version": metadata["model_version"],
        "model_family": metadata["model_family"],
        "validated_files": sorted(filenames.values()),
    }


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
    if abs(value - EXPECTED_THRESHOLD) > 1e-12:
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
            if abs(float(actual_value) - expected_value) > 1e-12:
                raise ValueError(
                    f"{source_name} {field_name} must be "
                    f"{expected_value:.2f}; found {float(actual_value):.2f}"
                )
        elif actual_value != expected_value:
            raise ValueError(
                f"{source_name} {field_name} must be "
                f"{expected_value!r}; found {actual_value!r}"
            )


def _validate_evaluation_report(evaluation_report: Any, source_name: str) -> None:
    if not isinstance(evaluation_report, dict):
        raise ValueError(f"{source_name} must contain a JSON object")
    for field_name in ("validation_metrics", "test_metrics"):
        if field_name not in evaluation_report:
            raise ValueError(
                f"{source_name} is missing {field_name}"
            )
        if not isinstance(evaluation_report[field_name], dict):
            raise ValueError(
                f"{source_name} {field_name} must be an object"
            )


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
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        return joblib.load(path)
    finally:
        pathlib.PosixPath = original_posix_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate an Owner-approved CatBoost bundle directory or archive."
    )
    bundle = parser.add_mutually_exclusive_group(required=True)
    bundle.add_argument(
        "--artifact-zip",
        help="Path to a current or legacy CatBoost bundle zip.",
    )
    bundle.add_argument("--artifact-dir", help="Path to a newly generated CatBoost bundle directory.")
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
