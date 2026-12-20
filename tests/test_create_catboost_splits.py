import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.data import create_catboost_splits as split_script
from fraud_detection.training import catboost_training

RAW = Path("lakehouse/raw")


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        (range(20), (14, 17)),
        # A tie across either cutoff moves every tied row to the later split.
        ([*range(12), 12, 12, 12, 15, 16, 16, 18, 19], (12, 16)),
    ],
)
def test_cutoffs_follow_the_reference_split(times, expected):
    shuffled = pd.Series(times).sample(frac=1, random_state=0)
    assert split_script._chronological_cutoffs(shuffled) == expected


def test_cutoffs_reject_missing_times_and_tiny_inputs():
    with pytest.raises(ValueError, match="requires TransactionDT"):
        split_script._chronological_cutoffs(pd.Series([1.0, None]))
    with pytest.raises(ValueError, match="Too few"):
        split_script._chronological_cutoffs(pd.Series([1, 2, 3]))


@pytest.mark.parametrize("destination", ["tmp/splits", "lakehouse/splits", "existing"])
def test_output_must_be_a_new_split_directory(monkeypatch, tmp_path, destination):
    monkeypatch.setattr(split_script, "PROJECT_ROOT", tmp_path)
    if destination == "existing":
        destination = "lakehouse/splits/catboost"
        (tmp_path / destination).mkdir(parents=True)
    with pytest.raises((ValueError, FileExistsError), match="new"):
        split_script._output_directory(Path(destination))


@pytest.fixture
def raw_project(monkeypatch, tmp_path):
    pytest.importorskip("pyarrow")
    columns = catboost_training.CATBOOST_RAW_INPUT_COLUMNS
    text = catboost_training._TEXT_RAW_COLUMNS
    ids = list(range(1, 21))
    values = {name: ["a"] * 20 if name in text else [1.0] * 20 for name in columns}
    values["TransactionDT"] = [*range(12), 12, 12, 12, 15, 16, 16, 18, 19]
    identity_columns = [name for name in columns if name.startswith(("id_", "Device"))]
    transactions = pd.DataFrame(
        {
            "TransactionID": ids,
            "isFraud": [0, 1] * 10,
            **{name: values[name] for name in columns if name not in identity_columns},
        }
    )
    identity = pd.DataFrame(
        {"TransactionID": ids, **{name: values[name] for name in identity_columns}}
    )
    raw = tmp_path / RAW
    raw.mkdir(parents=True)
    # Reverse the rows so that the command has to restore time order.
    transactions[::-1].to_parquet(raw / "train_transaction.parquet", index=False)
    identity[identity["TransactionID"] % 2 == 0].to_parquet(
        raw / "train_identity.parquet", index=False
    )
    monkeypatch.setattr(split_script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(split_script, "_clean_source_revision", lambda: "a" * 40)
    return tmp_path


def _create():
    return split_script.create_catboost_splits(
        transaction_path=RAW / "train_transaction.parquet",
        identity_path=RAW / "train_identity.parquet",
        output_dir=Path("lakehouse/splits/catboost"),
    )


@pytest.mark.parametrize("directory", ["tmp", "lakehouse/external", "lakehouse/curated"])
def test_command_rejects_inputs_outside_raw(monkeypatch, tmp_path, directory):
    monkeypatch.setattr(split_script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(split_script, "_clean_source_revision", lambda: "a" * 40)
    with pytest.raises(ValueError, match="under lakehouse/raw/"):
        split_script.create_catboost_splits(
            transaction_path=Path(directory) / "train_transaction.parquet",
            identity_path=RAW / "train_identity.parquet",
            output_dir=Path("lakehouse/splits/catboost"),
        )


def test_command_writes_splits_accepted_by_the_trainer(monkeypatch, raw_project):
    reads = []
    read_parquet = pd.read_parquet

    def spy(path, **kwargs):
        frame = read_parquet(path, **kwargs)
        reads.append((path.name, frame))
        return frame

    monkeypatch.setattr(split_script.pd, "read_parquet", spy)
    record = _create()
    monkeypatch.undo()

    # Test rows contribute their timestamps and nothing else.
    for name, frame in reads:
        if name == "train_transaction.parquet" and len(frame) == 20:
            assert list(frame.columns) == ["TransactionDT"]
    directory = raw_project / "lakehouse/splits/catboost"
    assert sorted(path.name for path in directory.iterdir()) == [
        "split_record.json",
        "train.parquet",
        "validation.parquet",
    ]
    assert list(directory.parent.iterdir()) == [directory]
    assert json.loads((directory / "split_record.json").read_text()) == record

    splits = []
    for name in ("train", "validation"):
        path = raw_project / record[name]["path"]
        assert record[name]["sha256"] == sha256(path.read_bytes()).hexdigest()
        frame, _ = catboost_training.load_catboost_candidate_split(
            path, record[name]["sha256"]
        )
        splits.append(frame)
    catboost_training.validate_catboost_candidate_splits(*splits)
    assert splits[0]["TransactionID"].tolist() == list(range(1, 13))
    assert sorted(splits[1]["TransactionID"]) == [13, 14, 15, 16]
    assert splits[0]["DeviceType"].isna().tolist() == [True, False] * 6
    assert record["test"] == {
        "status": "sealed",
        "rows": 4,
        "first_transaction_dt": 16,
    }


def test_command_leaves_no_output_for_an_unexpected_raw_column(raw_project):
    path = raw_project / RAW / "train_transaction.parquet"
    frame = pd.read_parquet(path)
    frame.rename(columns={"V1": "future_transaction_count"}).to_parquet(path)

    with pytest.raises(ValueError, match="unexpected.*future_transaction_count"):
        _create()
    assert not (raw_project / "lakehouse/splits").exists()
