import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest

from fraud_detection.serving.model_bundles import CATBOOST_BUNDLE_FILES, LEGACY_CATBOOST_BUNDLE_FILES
from fraud_detection.bundles import validate_catboost_bundle as validation_script


def test_validator_accepts_current_bundle_names(monkeypatch, tmp_path):
    bundle = tmp_path / "catboost.zip"
    legacy_payloads = make_valid_json_payloads()
    with zipfile.ZipFile(bundle, mode="w") as archive:
        for key, filename in CATBOOST_BUNDLE_FILES.items():
            legacy_name = LEGACY_CATBOOST_BUNDLE_FILES[key]
            if legacy_name in legacy_payloads:
                archive.writestr(filename, json.dumps(legacy_payloads[legacy_name]))
            else:
                archive.writestr(filename, "stub member")

    loaded_names = []
    monkeypatch.setattr(
        validation_script, "_load_joblib_member", lambda _archive, name: loaded_names.append(name)
    )
    result = validation_script.validate_catboost_bundle(bundle)

    assert set(result["validated_files"]) == set(CATBOOST_BUNDLE_FILES.values())
    assert loaded_names == ["model.joblib", "feature_transformer.joblib"]


def test_validator_checks_feature_order_in_a_new_bundle_directory(monkeypatch, tmp_path):
    payloads = make_valid_json_payloads()
    version = "catboost-20261216T140000Z-0123abcd"
    payloads["metadata_v2.json"] = {**make_valid_metadata(), "model_version": version}
    for key, name in CATBOOST_BUNDLE_FILES.items():
        content = payloads.get(LEGACY_CATBOOST_BUNDLE_FILES[key], "stub")
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")

    columns = payloads["feature_columns_v2.json"]
    model = SimpleNamespace(feature_names_=columns)
    transformer = SimpleNamespace(feature_names_=columns)
    monkeypatch.setattr(
        validation_script, "_load_joblib_path",
        lambda path: model if path.name == "model.joblib" else transformer,
    )

    assert validation_script.validate_catboost_bundle_directory(tmp_path)["model_version"] == version
    model.feature_names_ = list(reversed(columns))
    with pytest.raises(ValueError, match="model feature order"):
        validation_script.validate_catboost_bundle_directory(tmp_path)


def test_catboost_catboost_artifact_validation_succeeds(tmp_path):
    artifact_zip = make_fake_artifact_zip(tmp_path)

    result = validation_script.validate_catboost_bundle(artifact_zip)

    assert result["feature_count"] == validation_script.EXPECTED_FEATURE_COUNT
    assert result["threshold"] == validation_script.EXPECTED_THRESHOLD
    assert result["model_version"] == "v2"
    assert result["model_family"] == "catboost"
    assert set(result["validated_files"]) == validation_script.REQUIRED_ARTIFACT_FILES


def test_catboost_catboost_artifact_validation_rejects_missing_zip(tmp_path):
    missing_zip = tmp_path / "missing_model_v2_catboost_artifacts.zip"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        validation_script.validate_catboost_bundle(missing_zip)


def test_catboost_catboost_artifact_validation_rejects_missing_file_inside_zip(
    tmp_path,
):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        omitted_files={"threshold_v2.json"},
    )

    with pytest.raises(ValueError, match="missing required files"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_wrong_feature_count(tmp_path):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        overrides={"feature_columns_v2.json": ["feature_a", "feature_b"]},
    )

    with pytest.raises(ValueError, match="exactly 831"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_wrong_threshold(tmp_path):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        overrides={"threshold_v2.json": {"threshold": 0.20}},
    )

    with pytest.raises(ValueError, match="threshold 0.10"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_wrong_metadata(tmp_path):
    metadata = make_valid_metadata()
    metadata["model_family"] = "lightgbm"
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        overrides={"metadata_v2.json": metadata},
    )

    with pytest.raises(ValueError, match="model_family"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_invalid_joblib_file(tmp_path):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        invalid_joblib_files={"fraud_catboost_v2.joblib"},
    )

    with pytest.raises(ValueError, match="Unable to load fraud_catboost_v2.joblib"):
        validation_script.validate_catboost_bundle(artifact_zip)


def make_fake_artifact_zip(
    tmp_path: Path,
    *,
    omitted_files: set[str] | None = None,
    overrides: dict[str, object] | None = None,
    invalid_joblib_files: set[str] | None = None,
) -> Path:
    omitted_files = omitted_files or set()
    overrides = overrides or {}
    invalid_joblib_files = invalid_joblib_files or set()

    artifact_zip = tmp_path / "model_v2_catboost_artifacts.zip"
    with zipfile.ZipFile(artifact_zip, mode="w") as archive:
        for filename, payload in make_valid_json_payloads().items():
            if filename in omitted_files:
                continue
            archive.writestr(
                filename,
                json.dumps(overrides.get(filename, payload)),
            )

        for filename in (
            "fraud_catboost_v2.joblib",
            "feature_transformer_v2.joblib",
        ):
            if filename in omitted_files:
                continue
            if filename in invalid_joblib_files:
                archive.writestr(filename, b"not a joblib artifact")
            else:
                archive.write(make_temp_joblib(tmp_path, filename), arcname=filename)

    return artifact_zip


def make_valid_json_payloads() -> dict[str, object]:
    return {
        "feature_columns_v2.json": [
            f"feature_{idx}"
            for idx in range(validation_script.EXPECTED_FEATURE_COUNT)
        ],
        "threshold_v2.json": {"threshold": validation_script.EXPECTED_THRESHOLD},
        "metadata_v2.json": make_valid_metadata(),
        "model_v2_evaluation_report.json": {
            "validation_metrics": {"recall": 0.90},
            "test_metrics": {"recall": 0.88},
        },
    }


def make_valid_metadata() -> dict[str, object]:
    return {
        "model_version": "v2",
        "model_family": "catboost",
        "n_features": validation_script.EXPECTED_FEATURE_COUNT,
        "threshold": validation_script.EXPECTED_THRESHOLD,
    }


def make_temp_joblib(tmp_path: Path, filename: str) -> Path:
    joblib_path = tmp_path / filename
    joblib.dump({"artifact": filename}, joblib_path)
    return joblib_path
