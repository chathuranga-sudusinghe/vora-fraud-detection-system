import json
import zipfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest

from vora_fds.bundles import validate_catboost_bundle as validation_script
from vora_fds.serving.model_bundles import CATBOOST_BUNDLE_FILES

TEST_MODEL_VERSION = "catboost-v0.5.0-20261216T140000Z-0123abcd"


def test_validator_accepts_current_bundle_names(monkeypatch, tmp_path):
    bundle = tmp_path / "catboost.zip"
    payloads = make_valid_json_payloads()
    with zipfile.ZipFile(bundle, mode="w") as archive:
        for filename in CATBOOST_BUNDLE_FILES.values():
            if filename in payloads:
                archive.writestr(filename, json.dumps(payloads[filename]))
            else:
                archive.writestr(filename, "stub member")

    loaded_names = []
    monkeypatch.setattr(
        validation_script,
        "_load_joblib_member",
        lambda _archive, name: loaded_names.append(name),
    )
    result = validation_script.validate_catboost_bundle(bundle)

    assert set(result["validated_files"]) == set(CATBOOST_BUNDLE_FILES.values())
    assert loaded_names == ["model.joblib", "feature_transformer.joblib"]


def test_validator_checks_feature_order_in_a_new_bundle_directory(
    monkeypatch, tmp_path
):
    payloads = make_valid_json_payloads()
    version = "catboost-20261216T140000Z-0123abcd"
    report = {
        **payloads["evaluation_report.json"],
        "validation_metrics": make_metrics(),
    }
    payloads["evaluation_report.json"] = report
    payloads["metadata.json"] = {
        **make_valid_metadata(),
        **report,
        "model_version": version,
        "execution_device": "CPU",
    }
    for name in CATBOOST_BUNDLE_FILES.values():
        content = payloads.get(name, "stub")
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="requires a regular manifest"):
        validation_script.validate_catboost_bundle_directory(tmp_path)
    manifest = make_candidate_manifest(tmp_path, version, report)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    columns = payloads["feature_columns.json"]
    model = SimpleNamespace(feature_names_=columns)
    transformer = SimpleNamespace(feature_names_=columns)
    monkeypatch.setattr(
        validation_script,
        "_load_joblib_path",
        lambda path: model if path.name == "model.joblib" else transformer,
    )

    assert (
        validation_script.validate_catboost_bundle_directory(tmp_path)["model_version"]
        == version
    )
    model.feature_names_ = list(reversed(columns))
    with pytest.raises(ValueError, match="model feature order"):
        validation_script.validate_catboost_bundle_directory(tmp_path)


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "missing_manifest",
        "changed_model",
        "test_metrics",
        "status_mismatch",
        "missing_inputs",
        "bad_split_sha256",
        "bad_commit",
        "bad_release_target",
        "missing_dependency",
        "missing_device",
        "invalid_boundary",
        "missing_run_id",
        "bad_created_utc",
        "device_mismatch",
        "manifest_metrics",
        "metadata_metrics",
        "empty_metrics",
        "metrics_threshold",
        "text_metric",
        "bad_confusion_matrix",
    ],
)
def test_pending_candidate_validation_checks_manifest_before_loading(
    case, monkeypatch, tmp_path
):
    payloads = make_valid_json_payloads()
    version = "catboost-20261216T140000Z-0123abcd"
    payloads["metadata.json"] = {
        **make_valid_metadata(),
        "model_version": version,
        "validation_metrics": {} if case == "metadata_metrics" else make_metrics(),
        "test_evaluation_status": "pending",
        "execution_device": "GPU" if case == "device_mismatch" else "CPU",
    }
    report = {"validation_metrics": make_metrics(), "test_evaluation_status": "pending"}
    bad_metrics = {
        "empty_metrics": {},
        "metrics_threshold": {**make_metrics(), "threshold": 0.20},
        "text_metric": {**make_metrics(), "pr_auc": "0.5"},
        "bad_confusion_matrix": {**make_metrics(), "confusion_matrix": {"tn": 1}},
    }
    if case in bad_metrics:
        report["validation_metrics"] = bad_metrics[case]
        payloads["metadata.json"]["validation_metrics"] = bad_metrics[case]
    if case == "test_metrics":
        report["test_metrics"] = {"recall": 0.99}
    if case == "status_mismatch":
        report = {
            "validation_metrics": {"recall": 0.90},
            "test_metrics": {"recall": 0.99},
        }
    payloads["evaluation_report.json"] = report
    for name in CATBOOST_BUNDLE_FILES.values():
        content = payloads.get(name, "stub")
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")

    if case != "missing_manifest":
        manifest = make_candidate_manifest(tmp_path, version, dict(report))
        inputs = manifest["inputs"]
        if case == "missing_inputs":
            inputs.pop("validation")
        if case == "bad_split_sha256":
            inputs["train"]["sha256"] = "not-a-hash"
        if case == "bad_commit":
            manifest["git_sha"] = "branch-name"
        if case == "bad_release_target":
            inputs["release_target"] = "v1.0.0"
        if case == "missing_dependency":
            inputs["dependency_versions"].pop("pyarrow")
        if case == "missing_device":
            inputs.pop("execution_device")
        if case == "missing_run_id":
            manifest.pop("run_id")
        if case == "bad_created_utc":
            manifest["created_utc"] = "2026-12-16T14:00:00"
        if case == "manifest_metrics":
            manifest["metrics"]["validation_metrics"] = {"recall": 0.10}
        if case == "invalid_boundary":
            inputs["validation"]["first_transaction_dt"] = 1
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if case == "changed_model":
        (tmp_path / "model.joblib").write_bytes(b"changed stub")

    loaded = []

    def load_stub(path):
        loaded.append(path.name)
        return SimpleNamespace(feature_names_=payloads["feature_columns.json"])

    monkeypatch.setattr(validation_script, "_load_joblib_path", load_stub)
    if case == "valid":
        result = validation_script.validate_catboost_bundle_directory(tmp_path)
        assert result["model_version"] == version
        assert result["test_evaluation_status"] == "pending"
        assert loaded == ["feature_transformer.joblib", "model.joblib"]
    else:
        messages = {
            "missing_manifest": "requires a regular manifest",
            "changed_model": "checksum does not match model.joblib",
            "test_metrics": "cannot contain test_metrics",
            "status_mismatch": "must agree on Test evaluation status",
            "missing_inputs": "Validation split record",
            "bad_split_sha256": "valid Train SHA-256",
            "bad_commit": "does not match the bundle metadata",
            "bad_release_target": "v0.5.0 release target",
            "missing_dependency": "missing required dependency versions",
            "missing_device": "identify the execution device",
            "invalid_boundary": "Train timestamps before Validation",
            "missing_run_id": "does not match the bundle metadata",
            "bad_created_utc": "does not match the bundle metadata",
            "device_mismatch": "must agree on the device",
            "manifest_metrics": "report metrics must agree",
            "metadata_metrics": "report metrics must agree",
            "empty_metrics": "require roc_auc",
            "metrics_threshold": "must contain threshold 0.10",
            "text_metric": "require pr_auc",
            "bad_confusion_matrix": "require a confusion matrix",
        }
        error_type = TypeError if case == "missing_inputs" else ValueError
        with pytest.raises(error_type, match=messages[case]):
            validation_script.validate_catboost_bundle_directory(tmp_path)
        assert loaded == []


def make_metrics():
    return {
        "roc_auc": 0.9,
        "pr_auc": 0.5,
        "precision": 0.4,
        "recall": 0.9,
        "f1_score": 0.55,
        "alert_rate": 0.1,
        "threshold": 0.1,
        "confusion_matrix": {"tn": 1, "fp": 0, "fn": 0, "tp": 1},
    }


def make_candidate_manifest(directory, version, metrics):
    return {
        "run_id": version,
        "created_utc": "2026-12-16T14:00:00+00:00",
        "stage": "catboost_candidate_training",
        "git_sha": "a" * 40,
        "metrics": metrics,
        "inputs": {
            "release_target": "v0.5.0",
            "execution_device": "CPU",
            "train": {
                "path": "train.parquet",
                "sha256": "1" * 64,
                "rows": 2,
                "first_transaction_dt": 10,
                "last_transaction_dt": 20,
            },
            "validation": {
                "path": "validation.parquet",
                "sha256": "2" * 64,
                "rows": 2,
                "first_transaction_dt": 30,
                "last_transaction_dt": 40,
            },
            "dependency_versions": {
                name: "stub"
                for name in (
                    "python",
                    "catboost",
                    "joblib",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "pyarrow",
                )
            },
        },
        "outputs": {
            "model_version": version,
            "bundle_sha256": {
                name: sha256((directory / name).read_bytes()).hexdigest()
                for name in CATBOOST_BUNDLE_FILES.values()
            },
        },
    }


def test_catboost_catboost_artifact_validation_succeeds(tmp_path):
    artifact_zip = make_fake_artifact_zip(tmp_path)

    result = validation_script.validate_catboost_bundle(artifact_zip)

    assert result["feature_count"] == validation_script.EXPECTED_FEATURE_COUNT
    assert result["threshold"] == validation_script.EXPECTED_THRESHOLD
    assert result["model_version"] == TEST_MODEL_VERSION
    assert result["model_family"] == "catboost"
    assert set(result["validated_files"]) == validation_script.REQUIRED_ARTIFACT_FILES


def test_catboost_catboost_artifact_validation_rejects_missing_zip(tmp_path):
    missing_zip = tmp_path / "missing_catboost_bundle.zip"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        validation_script.validate_catboost_bundle(missing_zip)


def test_catboost_catboost_artifact_validation_rejects_missing_file_inside_zip(
    tmp_path,
):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        omitted_files={"threshold.json"},
    )

    with pytest.raises(ValueError, match="missing required files"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_wrong_feature_count(tmp_path):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        overrides={"feature_columns.json": ["feature_a", "feature_b"]},
    )

    with pytest.raises(ValueError, match="exactly 831"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_wrong_threshold(tmp_path):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        overrides={"threshold.json": {"threshold": 0.20}},
    )

    with pytest.raises(ValueError, match="threshold 0.10"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_wrong_metadata(tmp_path):
    metadata = make_valid_metadata()
    metadata["model_family"] = "lightgbm"
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        overrides={"metadata.json": metadata},
    )

    with pytest.raises(ValueError, match="model_family"):
        validation_script.validate_catboost_bundle(artifact_zip)


@pytest.mark.parametrize("name", ["threshold.json", "metadata.json"])
def test_validator_rejects_nonfinite_threshold(tmp_path, name):
    payload = {**make_valid_json_payloads()[name], "threshold": float("nan")}
    artifact_zip = make_fake_artifact_zip(tmp_path, overrides={name: payload})

    with pytest.raises(ValueError, match="threshold"):
        validation_script.validate_catboost_bundle(artifact_zip)


def test_catboost_catboost_artifact_validation_rejects_invalid_joblib_file(tmp_path):
    artifact_zip = make_fake_artifact_zip(
        tmp_path,
        invalid_joblib_files={"model.joblib"},
    )

    with pytest.raises(ValueError, match="Unable to load model.joblib"):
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

    artifact_zip = tmp_path / "catboost_bundle.zip"
    with zipfile.ZipFile(artifact_zip, mode="w") as archive:
        for filename, payload in make_valid_json_payloads().items():
            if filename in omitted_files:
                continue
            archive.writestr(
                filename,
                json.dumps(overrides.get(filename, payload)),
            )

        for filename in (
            "model.joblib",
            "feature_transformer.joblib",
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
        "feature_columns.json": [
            f"feature_{idx}" for idx in range(validation_script.EXPECTED_FEATURE_COUNT)
        ],
        "threshold.json": {"threshold": validation_script.EXPECTED_THRESHOLD},
        "metadata.json": make_valid_metadata(),
        "evaluation_report.json": {
            "validation_metrics": {"recall": 0.90},
            "test_metrics": {"recall": 0.88},
        },
    }


def make_valid_metadata() -> dict[str, object]:
    return {
        "model_version": TEST_MODEL_VERSION,
        "model_family": "catboost",
        "n_features": validation_script.EXPECTED_FEATURE_COUNT,
        "threshold": validation_script.EXPECTED_THRESHOLD,
    }


def make_temp_joblib(tmp_path: Path, filename: str) -> Path:
    joblib_path = tmp_path / filename
    joblib.dump({"artifact": filename}, joblib_path)
    return joblib_path
