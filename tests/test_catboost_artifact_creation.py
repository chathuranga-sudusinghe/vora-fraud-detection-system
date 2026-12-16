import sys
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.bundles import create_catboost_bundle as artifact_script
from fraud_detection.serving.model_bundles import CATBOOST_BUNDLE_FILES


def test_cli_routes_bundle_to_selected_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(artifact_script, "PROJECT_ROOT", tmp_path)
    output_dir = tmp_path / "tmp" / "bundle"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "create_catboost_bundle.py",
            "--device",
            "GPU",
            "--confirm-test-evaluation",
            "--write-artifacts",
            "--output-dir",
            str(output_dir),
        ],
    )

    def fake_create_bundle(*, artifact_paths, write_artifacts, overwrite_existing, device):
        assert artifact_paths == {
            name: output_dir / filename
            for name, filename in CATBOOST_BUNDLE_FILES.items()
        }
        artifact_script.validate_catboost_bundle_paths(
            artifact_paths, write_artifacts=write_artifacts, overwrite_existing=overwrite_existing
        )
        assert write_artifacts is True
        assert overwrite_existing is False
        assert device == "GPU"
        return {}

    monkeypatch.setattr(artifact_script, "create_catboost_bundle", fake_create_bundle)
    assert artifact_script.main() == 0


@pytest.mark.parametrize(
    "args",
    [
        ["--device", "GPU", "--output-dir", "tmp/candidate"],
        ["--device", "GPU", "--confirm-test-evaluation", "--write-artifacts"],
        ["--confirm-test-evaluation", "--output-dir", "tmp/candidate"],
        [
            "--device",
            "CPU",
            "--confirm-test-evaluation",
            "--write-artifacts",
            "--output-dir",
            "artifacts/candidate",
        ],
    ],
)
def test_cli_rejects_missing_run_requirements(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["create_catboost_bundle.py", *args])
    monkeypatch.setattr(
        artifact_script,
        "create_catboost_bundle",
        lambda **_: pytest.fail("Unexpected training"),
    )
    with pytest.raises(SystemExit) as error:
        artifact_script.main()
    assert error.value.code == 2


def test_writer_rejects_serving_destination(monkeypatch):
    monkeypatch.setattr(
        artifact_script,
        "load_transaction_identity_dataset",
        lambda **_: pytest.fail("Unexpected data load"),
    )
    with pytest.raises(ValueError, match="outside serving directories"):
        artifact_script.create_catboost_bundle(
            artifact_paths=artifact_script.CATBOOST_ARTIFACT_PATHS,
            write_artifacts=True,
        )


def test_catboost_artifact_creation_dry_run_does_not_write(monkeypatch, tmp_path):
    install_artifact_creation_monkeypatches(monkeypatch)
    artifact_paths = make_temp_artifact_paths(tmp_path)

    def fail_write(*args, **kwargs):
        raise AssertionError("dry-run must not write artifacts")

    monkeypatch.setattr(artifact_script, "write_catboost_bundle", fail_write)

    summary = artifact_script.create_catboost_bundle(
        artifact_paths=artifact_paths,
        write_artifacts=False,
    )

    assert summary["would_write_artifacts"] is False
    assert summary["artifacts_written"] is False
    assert summary["feature_count"] == artifact_script.EXPECTED_CATBOOST_FEATURE_COUNT
    assert summary["threshold"] == artifact_script.CATBOOST_BUNDLE_THRESHOLD
    assert not any(path.exists() for path in artifact_paths.values())


def test_catboost_artifact_creation_rejects_existing_catboost_without_overwrite(tmp_path):
    artifact_paths = make_temp_artifact_paths(tmp_path)
    artifact_paths["threshold"].write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="choose a new output directory"):
        artifact_script.validate_catboost_bundle_paths(
            artifact_paths,
            write_artifacts=True,
            overwrite_existing=False,
        )


def test_catboost_artifact_creation_allows_existing_catboost_with_overwrite(tmp_path):
    artifact_paths = make_temp_artifact_paths(tmp_path)
    artifact_paths["threshold"].write_text("{}", encoding="utf-8")

    artifact_script.validate_catboost_bundle_paths(
        artifact_paths,
        write_artifacts=True,
        overwrite_existing=True,
    )


def test_catboost_artifact_creation_rejects_legacy_lightgbm_artifact_names(tmp_path):
    artifact_paths = make_temp_artifact_paths(tmp_path)
    artifact_paths["model"] = tmp_path / "fraud_lgbm_v1.joblib"

    with pytest.raises(ValueError, match="legacy LightGBM artifacts"):
        artifact_script.validate_catboost_bundle_paths(
            artifact_paths,
            write_artifacts=False,
            overwrite_existing=False,
        )


def test_catboost_artifact_creation_rejects_non_catboost_artifact_names(tmp_path):
    artifact_paths = make_temp_artifact_paths(tmp_path)
    artifact_paths["model"] = tmp_path / "fraud_catboost.joblib"

    with pytest.raises(ValueError, match="legacy CatBoost filenames"):
        artifact_script.validate_catboost_bundle_paths(
            artifact_paths,
            write_artifacts=False,
            overwrite_existing=False,
        )


def test_catboost_artifact_creation_rejects_unexpected_threshold(
    monkeypatch,
    tmp_path,
):
    install_artifact_creation_monkeypatches(monkeypatch)

    with pytest.raises(ValueError, match="requires threshold"):
        artifact_script.create_catboost_bundle(
            artifact_paths=make_temp_artifact_paths(tmp_path),
            threshold=0.20,
        )


def test_catboost_artifact_creation_rejects_wrong_feature_count(
    monkeypatch,
    tmp_path,
):
    install_artifact_creation_monkeypatches(monkeypatch, feature_count=3)

    with pytest.raises(ValueError, match="Expected 831"):
        artifact_script.create_catboost_bundle(
            artifact_paths=make_temp_artifact_paths(tmp_path),
        )


def test_catboost_artifact_creation_writes_only_explicit_temp_catboost_artifacts(
    monkeypatch,
    tmp_path,
):
    install_artifact_creation_monkeypatches(monkeypatch)
    artifact_paths = make_temp_artifact_paths(tmp_path)

    summary = artifact_script.create_catboost_bundle(
        artifact_paths=artifact_paths,
        write_artifacts=True,
        overwrite_existing=False,
    )

    assert summary["artifacts_written"] is True
    assert {path.name for path in artifact_paths.values()} == {
        "fraud_catboost_v2.joblib",
        "feature_transformer_v2.joblib",
        "feature_columns_v2.json",
        "metadata_v2.json",
        "threshold_v2.json",
        "model_v2_evaluation_report.json",
    }
    assert all(path.exists() for path in artifact_paths.values())


def install_artifact_creation_monkeypatches(monkeypatch, *, feature_count=831):
    monkeypatch.setattr(
        artifact_script,
        "load_transaction_identity_dataset",
        lambda transaction_path, identity_path: pd.DataFrame({"placeholder": [1]}),
    )
    monkeypatch.setattr(
        artifact_script,
        "prepare_time_based_train_val_test_split",
        lambda merged: synthetic_splits(),
    )
    monkeypatch.setattr(
        artifact_script,
        "CatBoostFeatureTransformer",
        lambda: FakeTransformer(feature_count),
    )
    monkeypatch.setattr(
        artifact_script,
        "train_catboost_default_candidate",
        fake_train_catboost_default_candidate,
    )


def make_temp_artifact_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "model": tmp_path / "fraud_catboost_v2.joblib",
        "transformer": tmp_path / "feature_transformer_v2.joblib",
        "feature_columns": tmp_path / "feature_columns_v2.json",
        "metadata": tmp_path / "metadata_v2.json",
        "threshold": tmp_path / "threshold_v2.json",
        "evaluation_report": tmp_path / "model_v2_evaluation_report.json",
    }


def synthetic_splits():
    return {
        "X_train": pd.DataFrame({"raw": [1, 2, 3, 4]}),
        "y_train": pd.Series([0, 1, 0, 1]),
        "X_val": pd.DataFrame({"raw": [5, 6, 7, 8]}),
        "y_val": pd.Series([0, 1, 0, 1]),
        "X_test": pd.DataFrame({"raw": [9, 10, 11, 12]}),
        "y_test": pd.Series([0, 1, 0, 1]),
    }


class FakeTransformer:
    def __init__(self, feature_count):
        self.categorical_columns_ = []
        self.feature_names_ = [f"feature_{idx}" for idx in range(feature_count)]

    def fit_transform(self, X):
        return pd.DataFrame(
            {
                feature_name: [float(idx)] * len(X)
                for idx, feature_name in enumerate(self.feature_names_)
            }
        )

    def transform(self, X):
        return self.fit_transform(X)


class FakeModel:
    best_iteration_ = 11


def fake_train_catboost_default_candidate(**kwargs):
    return {
        "model": FakeModel(),
        "execution_device": "GPU",
        "params": {"task_type": "GPU", "devices": "0"},
        "val_proba": [0.05, 0.95, 0.20, 0.80],
        "test_proba": [0.10, 0.90, 0.30, 0.70],
    }
