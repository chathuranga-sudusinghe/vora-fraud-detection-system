import json
import sys
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fraud_detection.bundles import create_catboost_bundle as artifact_script
from fraud_detection.bundles import validate_catboost_bundle as validation_script
from fraud_detection.serving.model_bundles import CATBOOST_BUNDLE_FILES
from fraud_detection.training import catboost_training
from fraud_detection.training.catboost_training import (
    validate_catboost_candidate_splits,
)

TRAIN_SHA256 = sha256(b"synthetic train").hexdigest()
VALIDATION_SHA256 = sha256(b"synthetic validation").hexdigest()
MODEL_VERSION = "catboost-v0.5.0-20261220T120000Z-0123abcd"


@pytest.fixture
def candidate_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(artifact_script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        artifact_script,
        "datetime",
        SimpleNamespace(now=lambda tz: datetime(2026, 12, 20, 12, tzinfo=UTC)),
    )
    monkeypatch.setattr(artifact_script, "uuid4", lambda: SimpleNamespace(hex="0123abcd"))
    splits = tmp_path / "lakehouse/splits/catboost"
    splits.mkdir(parents=True)
    train = splits / "train.csv"
    validation = splits / "validation.csv"
    train.touch()
    validation.touch()
    return train, validation, tmp_path / "artifacts" / "models" / MODEL_VERSION


def _split_frame(transaction_ids, times):
    raw = {
        name: ["a", "b"] if name in catboost_training._TEXT_RAW_COLUMNS else [1.0, 2.0]
        for name in catboost_training.CATBOOST_RAW_INPUT_COLUMNS
    }
    raw["TransactionDT"] = times
    return pd.DataFrame({"TransactionID": transaction_ids, "isFraud": [1, 0], **raw})


def _frames():
    return _split_frame([2, 1], [20, 10]), _split_frame([4, 3], [40, 30])


def _candidate_args(candidate_paths):
    train, validation, _ = candidate_paths
    return {
        "train_path": train,
        "train_sha256": TRAIN_SHA256,
        "validation_path": validation,
        "validation_sha256": VALIDATION_SHA256,
        "device": "CPU",
    }


@pytest.mark.parametrize(
    ("suffix", "case"),
    [
        ("csv", "valid"),
        ("parquet", "valid"),
        ("parquet", "wrong_digest"),
        ("parquet", "changed"),
    ],
)
def test_split_is_hashed_and_decoded_from_the_same_open_file(
    monkeypatch, tmp_path, suffix, case
):
    blob = b"TransactionID,TransactionDT,isFraud\n1,10,0\n"

    class OpenSplit(BytesIO):
        def fileno(self):
            return 7

    source = OpenSplit(blob)
    monkeypatch.setattr(Path, "open", lambda path, mode: source)
    mtimes = iter((0, int(case == "changed")))
    monkeypatch.setattr(
        catboost_training,
        "fstat",
        lambda fd: SimpleNamespace(st_size=len(blob), st_mtime_ns=next(mtimes)),
    )
    monkeypatch.setattr(
        catboost_training,
        "file_sha256",
        lambda handle: sha256(handle.read()).hexdigest(),
    )

    def read_stub(handle, **kwargs):
        assert case != "wrong_digest", "An unapproved input must not be decoded."
        assert handle is source and handle.read() == blob
        assert kwargs == ({"engine": "pyarrow"} if suffix == "parquet" else {})
        return pd.DataFrame({"TransactionID": [1]})

    monkeypatch.setattr(pd, f"read_{suffix}", read_stub)
    path = tmp_path / f"synthetic.{suffix}"
    expected = sha256(blob).hexdigest()
    if case == "wrong_digest":
        with pytest.raises(ValueError, match="approved SHA-256"):
            catboost_training.load_catboost_candidate_split(path, TRAIN_SHA256)
        return
    if case == "changed":
        with pytest.raises(ValueError, match="changed while reading"):
            catboost_training.load_catboost_candidate_split(path, expected)
        return

    frame, digest = catboost_training.load_catboost_candidate_split(path, expected)

    assert frame["TransactionID"].tolist() == [1]
    assert digest == expected


@pytest.mark.parametrize(
    ("device_args", "expected_device"), [([], "GPU"), (["--device", "CPU"], "CPU")]
)
def test_cli_accepts_candidate_inputs_and_selects_device(
    monkeypatch, candidate_paths, device_args, expected_device
):
    train, validation, _ = candidate_paths
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "create_catboost_bundle.py",
            "--train-path",
            str(train),
            "--train-sha256",
            TRAIN_SHA256,
            "--validation-path",
            str(validation),
            "--validation-sha256",
            VALIDATION_SHA256,
            *device_args,
        ],
    )
    received = []
    monkeypatch.setattr(
        artifact_script,
        "create_catboost_bundle",
        lambda **kwargs: received.append(kwargs) or {},
    )

    assert artifact_script.main() == 0
    assert received == [{**_candidate_args(candidate_paths), "device": expected_device}]


@pytest.mark.parametrize("digest", [TRAIN_SHA256, "invalid"])
def test_cli_reads_default_split_record(monkeypatch, candidate_paths, tmp_path, digest):
    train, validation, _ = candidate_paths
    record = train.parent / "split_record.json"
    record.write_text(
        json.dumps(
            {
                "train": {
                    "path": train.relative_to(tmp_path).as_posix(),
                    "sha256": digest,
                },
                "validation": {
                    "path": validation.relative_to(tmp_path).as_posix(),
                    "sha256": VALIDATION_SHA256,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["create_catboost_bundle.py"])
    received = []
    monkeypatch.setattr(
        artifact_script,
        "create_catboost_bundle",
        lambda **kwargs: received.append(kwargs) or {},
    )

    if digest != TRAIN_SHA256:
        with pytest.raises(SystemExit, match="2"):
            artifact_script.main()
        assert received == []
        return

    assert artifact_script.main() == 0
    assert received == [
        {
            "train_path": train.relative_to(tmp_path),
            "train_sha256": TRAIN_SHA256,
            "validation_path": validation.relative_to(tmp_path),
            "validation_sha256": VALIDATION_SHA256,
            "device": "GPU",
        }
    ]


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--confirm-test-evaluation"],
        ["--test-path", "sealed.parquet"],
        ["--output-dir", "model_artifacts"],
    ],
)
def test_cli_rejects_missing_splits_and_test_options(
    monkeypatch, candidate_paths, extra
):
    train, validation, _ = candidate_paths
    args = ["create_catboost_bundle.py", "--device", "CPU"]
    if extra:
        args.extend(
            [
                "--train-path",
                str(train),
                "--train-sha256",
                TRAIN_SHA256,
                "--validation-path",
                str(validation),
                "--validation-sha256",
                VALIDATION_SHA256,
                *extra,
            ]
        )
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(
        artifact_script,
        "create_catboost_bundle",
        lambda **_: pytest.fail("Unexpected training."),
    )

    with pytest.raises(SystemExit, match="2"):
        artifact_script.main()


@pytest.mark.parametrize("destination", ["existing", "symlink"])
def test_candidate_rejects_unsafe_output_before_reading_inputs(
    monkeypatch, candidate_paths, destination
):
    _, _, output = candidate_paths
    if destination == "existing":
        output.mkdir(parents=True)
    else:
        legacy = output.parents[2] / "tmp"
        legacy.mkdir()
        output.parent.parent.mkdir()
        output.parent.symlink_to(legacy, target_is_directory=True)
    monkeypatch.setattr(
        artifact_script,
        "load_catboost_candidate_split",
        lambda *_: pytest.fail("Unexpected split read."),
    )

    expected = FileExistsError if destination == "existing" else ValueError
    with pytest.raises(expected):
        artifact_script.create_catboost_bundle(**_candidate_args(candidate_paths))


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("installed", "editable source checkout"),
        ("nested_copy", "Git repository root"),
        ("dirty", "clean Git checkout"),
        ("unknown_revision", "Unable to identify.*source revision"),
        ("outside", "under lakehouse/splits/"),
        ("tmp_input", "under lakehouse/splits/"),
        ("raw_input", "under lakehouse/splits/"),
        ("duplicate", "separate files"),
    ],
)
def test_trainer_rejects_unapproved_run_before_reading_inputs(
    monkeypatch, candidate_paths, tmp_path, case, error
):
    train, _, _ = candidate_paths
    args = _candidate_args(candidate_paths)
    code_root = tmp_path if case != "installed" else tmp_path / "site-packages"
    module_path = code_root / "src/fraud_detection/bundles/create_catboost_bundle.py"
    monkeypatch.setattr(artifact_script, "__file__", str(module_path))

    def git_output(command, *, cwd, text):
        assert cwd == tmp_path and text is True
        if command == ["git", "rev-parse", "--show-toplevel"]:
            root = cwd.parent if case == "nested_copy" else cwd
            return f"{root}\n"
        assert command == ["git", "status", "--porcelain=v1", "--untracked-files=all"]
        return " M source.py" if case == "dirty" else ""

    monkeypatch.setattr(artifact_script.subprocess, "check_output", git_output)
    monkeypatch.setattr(
        artifact_script,
        "get_git_sha",
        lambda root: None if case == "unknown_revision" else "a" * 40,
    )
    monkeypatch.setattr(
        artifact_script,
        "load_catboost_candidate_split",
        lambda *_: pytest.fail("Unexpected split read."),
    )
    if case == "outside":
        args["validation_path"] = Path(__file__).resolve()
    elif case in {"tmp_input", "raw_input"}:
        directory = tmp_path / ("tmp" if case == "tmp_input" else "lakehouse/raw")
        directory.mkdir(parents=True)
        args["validation_path"] = directory / "validation.csv"
        args["validation_path"].touch()
    elif case == "duplicate":
        args["validation_path"] = train
    with pytest.raises(ValueError, match=error):
        artifact_script.create_catboost_bundle(**args)


def test_trainer_fits_train_and_uses_only_validation_for_selection(monkeypatch):
    train, validation = _frames()
    train_labels, validation_labels = train["isFraud"], validation["isFraud"]
    pools = {id(train): object(), id(validation): object()}
    expected_labels = {id(train): train_labels, id(validation): validation_labels}
    calls = []

    class StubCatBoost:
        def __init__(self, **params):
            assert params["task_type"] == "CPU"
            assert params["random_seed"] == 42
            assert params["allow_writing_files"] is False

        def fit(self, pool, *, eval_set, use_best_model):
            assert pool is pools[id(train)]
            assert eval_set is pools[id(validation)]
            assert use_best_model is True
            calls.append("fit")

        def predict_proba(self, pool):
            assert pool is pools[id(validation)]
            calls.append("validation")
            return np.array([[0.99, 0.01], [0.30, 0.70]])

    fake_catboost = ModuleType("catboost")
    fake_catboost.CatBoostClassifier = StubCatBoost
    monkeypatch.setitem(sys.modules, "catboost", fake_catboost)
    monkeypatch.setattr(
        artifact_script, "get_catboost_availability", lambda: {"available": True}
    )

    def build_pool(features, labels, names):
        assert labels is expected_labels[id(features)]
        return pools[id(features)]

    monkeypatch.setattr(artifact_script, "_build_catboost_pool", build_pool)
    result = artifact_script.train_catboost_default_candidate(
        X_train=train,
        y_train=train_labels,
        X_val=validation,
        y_val=validation_labels,
        categorical_cols=[],
        device="CPU",
    )

    assert calls == ["fit", "validation"]
    assert result["val_proba"].tolist() == [0.01, 0.70]


@pytest.mark.parametrize(
    ("column", "values", "error"),
    [
        ("TransactionDT", [40, 20], "timestamps"),
        ("TransactionID", [4, 2], "disjoint transaction IDs"),
        ("TransactionDT", [40.0, 30.0], "input dtypes differ"),
        ("isFraud", [0, 0], "both binary labels"),
        ("uid_time_to_next", [1, 2], "unexpected.*uid_time_to_next"),
        ("V1", ["a", "b"], "unexpected dtypes.*V1"),
        ("ProductCD", [1, 2], "unexpected dtypes.*ProductCD"),
        ("ProductCD", pd.Categorical(["a", None]), "unexpected dtypes.*ProductCD"),
        ("card1", pd.array([1, None], dtype="Int64"), "unexpected dtypes.*card1"),
        ("card3", ["150", "150.0"], "unexpected dtypes.*card3"),
    ],
)
def test_candidate_rejects_invalid_split_contract(column, values, error):
    train, validation = _frames()
    validation[column] = values
    with pytest.raises(ValueError, match=error):
        validate_catboost_candidate_splits(train, validation)


def test_raw_input_schema_has_432_unique_fields():
    raw = catboost_training.CATBOOST_RAW_INPUT_COLUMNS

    assert len(raw) == len(set(raw)) == 432


def test_candidate_rejects_future_feature_that_preserves_the_feature_count():
    splits = [
        frame.rename(columns={"V1": "future_transaction_count"}) for frame in _frames()
    ]
    with pytest.raises(ValueError, match="unexpected.*future_transaction_count.*V1"):
        validate_catboost_candidate_splits(*splits)


def test_publication_never_replaces_an_existing_directory(tmp_path):
    staging, directory = tmp_path / "staging", tmp_path / "bundle"
    staging.mkdir()
    (staging / "manifest.json").touch()
    directory.mkdir()

    with pytest.raises(FileExistsError):
        catboost_training.publish_directory(staging, directory)
    assert list(directory.iterdir()) == []

    directory.rmdir()
    catboost_training.publish_directory(staging, directory)
    assert [path.name for path in directory.iterdir()] == ["manifest.json"]
    assert not staging.exists()


def test_candidate_rejects_reordered_raw_inputs():
    splits = [frame[[*frame.columns[:-2], *frame.columns[:-3:-1]]] for frame in _frames()]
    with pytest.raises(ValueError, match="approved order"):
        validate_catboost_candidate_splits(*splits)


def test_candidate_rejects_duplicate_csv_header(tmp_path):
    path = tmp_path / "train.csv"
    train, validation = _frames()
    pd.concat([train, train["card4"]], axis=1).to_csv(path, index=False)
    digest = sha256(path.read_bytes()).hexdigest()
    decoded, _ = catboost_training.load_catboost_candidate_split(path, digest)

    with pytest.raises(ValueError, match="unexpected.*card4.1"):
        validate_catboost_candidate_splits(decoded, validation)


def test_candidate_rejects_card_dtype_drift_between_splits():
    train, validation = _frames()
    train["card2"] = [150.0, float("nan")]
    validation["card2"] = [150, 151]

    with pytest.raises(ValueError, match="input dtypes differ.*card2"):
        validate_catboost_candidate_splits(train, validation)


@pytest.mark.parametrize(
    "case",
    ["valid", "source_changed", "feature_count", "model_order", "write_failure"],
)
def test_candidate_saves_current_bundle_with_validation_and_provenance(
    monkeypatch, candidate_paths, case
):
    train_path, validation_path, output = candidate_paths
    train, validation = _frames()
    columns = [
        f"feature_{index}"
        for index in range(
            artifact_script.EXPECTED_FEATURE_COUNT - int(case == "feature_count")
        )
    ]
    revision = "a" * 40
    revisions = iter((revision, "b" * 40 if case == "source_changed" else revision))
    read_paths = []
    other_transforms = []

    class StubTransformer:
        feature_names_ = columns

        def __init__(self):
            self.categorical_columns_ = []

        def fit_transform(self, frame):
            assert frame["TransactionID"].tolist() == [1, 2]
            assert "isFraud" not in frame
            return pd.DataFrame(0.0, index=frame.index, columns=columns)

        def transform(self, frame):
            other_transforms.append(frame["TransactionID"].tolist())
            return pd.DataFrame(0.0, index=frame.index, columns=columns)

    def read_stub(path, expected_sha256):
        read_paths.append(path)
        frame, digest = {
            train_path: (train, TRAIN_SHA256),
            validation_path: (validation, VALIDATION_SHA256),
        }[path]
        assert expected_sha256 == digest
        return frame, digest

    def train_stub(*, X_train, y_train, X_val, y_val, categorical_cols, device):
        assert list(X_train.columns) == list(X_val.columns) == columns
        assert y_train.tolist() == [0, 1]
        assert y_val.tolist() == [0, 1]
        assert categorical_cols == [] and device == "CPU"
        return {
            "model": SimpleNamespace(
                feature_names_=list(reversed(columns))
                if case == "model_order"
                else columns,
                best_iteration_=1,
            ),
            "params": {"random_seed": 42},
            "val_proba": [0.01, 0.7],
        }

    monkeypatch.setattr(
        artifact_script, "_clean_source_revision", lambda: next(revisions)
    )
    monkeypatch.setattr(
        artifact_script,
        "_dependency_versions",
        lambda *paths: {
            name: "stub"
            for name in (
                "python",
                "catboost",
                "joblib",
                "numpy",
                "pandas",
                "scikit-learn",
            )
        },
    )
    monkeypatch.setattr(artifact_script, "load_catboost_candidate_split", read_stub)
    monkeypatch.setattr(artifact_script, "CatBoostFeatureTransformer", StubTransformer)
    monkeypatch.setattr(artifact_script, "train_catboost_default_candidate", train_stub)

    def dump_stub(obj, path):
        if case == "write_failure":
            raise ValueError("synthetic write failure")
        path.write_bytes(b"placeholder")

    monkeypatch.setattr(artifact_script.joblib, "dump", dump_stub)
    candidate = _candidate_args(candidate_paths)
    if case != "valid":
        error = {
            "source_changed": "source revision changed",
            "feature_count": "Expected 831 CatBoost features",
            "model_order": "model feature order",
            "write_failure": "synthetic write failure",
        }[case]
        with pytest.raises(ValueError, match=error):
            artifact_script.create_catboost_bundle(**candidate)
        assert not output.exists()
        assert not list(output.parent.glob(f".{MODEL_VERSION}.*"))
        return

    summary = artifact_script.create_catboost_bundle(**candidate)

    assert list(output.parent.iterdir()) == [output]
    assert read_paths == [train_path, validation_path]
    assert other_transforms == [[3, 4]]
    assert {path.name for path in output.iterdir()} == {
        *CATBOOST_BUNDLE_FILES.values(),
        "manifest.json",
    }
    assert summary["model_version"] == MODEL_VERSION
    assert summary["manifest_path"] == f"artifacts/models/{MODEL_VERSION}/manifest.json"
    report = json.loads((output / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["model_version"] == MODEL_VERSION
    assert report["test_evaluation_status"] == "pending"
    assert "test_metrics" not in report
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["git_sha"] == revision
    assert manifest["inputs"]["release_target"] == "v0.5.0"
    assert manifest["inputs"]["train"] == {
        "path": "lakehouse/splits/catboost/train.csv",
        "sha256": TRAIN_SHA256,
        "rows": 2,
        "first_transaction_dt": 10,
        "last_transaction_dt": 20,
    }
    assert manifest["inputs"]["validation"] == {
        "path": "lakehouse/splits/catboost/validation.csv",
        "sha256": VALIDATION_SHA256,
        "rows": 2,
        "first_transaction_dt": 30,
        "last_transaction_dt": 40,
    }
    assert manifest["outputs"]["bundle_sha256"] == {
        name: sha256((output / name).read_bytes()).hexdigest()
        for name in CATBOOST_BUNDLE_FILES.values()
    }
    monkeypatch.setattr(
        validation_script,
        "_load_joblib_path",
        lambda path: SimpleNamespace(feature_names_=columns),
    )
    assert validation_script.validate_catboost_bundle_directory(output)[
        "test_evaluation_status"
    ] == ("pending")
