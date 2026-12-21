from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace

import pandas as pd
import pytest

from vora_fds.training import train_legacy_lightgbm as trainer


@pytest.fixture
def candidate_root(monkeypatch, tmp_path):
    root = tmp_path / "tmp" / "lightgbm"
    monkeypatch.setattr(trainer, "LIGHTGBM_CANDIDATE_ROOT", root)
    return root


@pytest.mark.parametrize("destination", ["outside", "symlink", "existing"])
def test_rejects_invalid_candidate_destination_before_preprocessing(
    destination, candidate_root, monkeypatch
):
    def unexpected_preprocessing():
        pytest.fail("Candidate destination must be checked before preprocessing.")

    monkeypatch.setattr(
        trainer, "FraudFeatureEngineeringEngine", unexpected_preprocessing
    )
    if destination == "outside":
        artifact_dir = candidate_root.parent / "outside"
    else:
        artifact_dir = candidate_root / "run"
        if destination == "symlink":
            candidate_root.parent.symlink_to(
                candidate_root.parent.parent, target_is_directory=True
            )
        else:
            artifact_dir.mkdir(parents=True)

    expected_error = FileExistsError if destination == "existing" else ValueError
    with pytest.raises(expected_error):
        trainer.run_training_pipeline(None, None, None, None, artifact_dir=artifact_dir)


@pytest.mark.parametrize("input_changed", [False, True])
def test_read_split_hashes_the_same_open_input_it_decodes(
    input_changed, monkeypatch, tmp_path
):
    blob = b"synthetic split bytes"
    frame = pd.DataFrame({"amount": [11.0, 12.0]})

    class OpenSplit(BytesIO):
        def fileno(self):
            return 7

    source = OpenSplit(blob)
    monkeypatch.setattr(Path, "open", lambda path, mode: source)
    metadata = iter((0, int(input_changed)))
    monkeypatch.setattr(
        trainer,
        "fstat",
        lambda fd: SimpleNamespace(st_size=len(blob), st_mtime_ns=next(metadata)),
    )

    def hash_stub(open_file):
        return sha256(open_file.read()).hexdigest()

    def read_stub(open_file):
        assert open_file is source
        assert open_file.read() == blob
        return frame

    monkeypatch.setattr(trainer, "file_sha256", hash_stub)
    monkeypatch.setattr(trainer.pd, "read_parquet", read_stub)
    path = tmp_path / "synthetic.parquet"
    if input_changed:
        with pytest.raises(ValueError, match="Input changed while reading"):
            trainer.read_split(path)
        return

    result, digest = trainer.read_split(path)
    assert result is frame
    assert digest == sha256(blob).hexdigest()


@pytest.mark.parametrize(
    ("state", "expected_error", "message"),
    [
        ("dirty", ValueError, "requires a clean Git checkout"),
        ("status_failed", CalledProcessError, "returned non-zero exit status"),
        ("unknown_revision", ValueError, "Unable to identify.*source revision"),
    ],
)
def test_main_refuses_unverified_source_before_reading_inputs(
    state, expected_error, message, monkeypatch
):
    def status_stub(command, **kwargs):
        assert command == ["git", "status", "--porcelain=v1", "--untracked-files=all"]
        if state == "status_failed":
            raise CalledProcessError(1, command)
        return "?? changed_source.py\n" if state == "dirty" else ""

    def unexpected_input(path):
        pytest.fail("Input was opened with an unverified source revision.")

    monkeypatch.setattr(trainer.subprocess, "check_output", status_stub)
    monkeypatch.setattr(trainer, "get_git_sha", lambda root: None)
    monkeypatch.setattr(trainer, "read_split", unexpected_input)
    with pytest.raises(expected_error, match=message):
        trainer.main()


@pytest.mark.parametrize(
    ("split_cutoff_day", "revision_changed"),
    [(120, False), (None, False), (None, True)],
)
def test_main_places_manifest_with_candidate_and_records_all_split_hashes(
    split_cutoff_day, revision_changed, candidate_root, monkeypatch, tmp_path
):
    names = ("X_train", "X_val", "y_train", "y_val")
    frames = {name: pd.DataFrame({name: [1, 0]}) for name in names}
    digests = {name: sha256(name.encode()).hexdigest() for name in names}
    read_paths = []
    manifests = []
    revision = "a" * 40
    final_revision = "b" * 40 if revision_changed else revision
    revisions = iter((revision, final_revision))
    monkeypatch.setattr(trainer, "workspace_root", lambda: tmp_path)
    monkeypatch.setattr(trainer.subprocess, "check_output", lambda *args, **kwargs: "")
    monkeypatch.setattr(trainer, "get_git_sha", lambda root: next(revisions))
    monkeypatch.setattr(trainer, "new_run_id", lambda prefix: f"{prefix}_synthetic")

    def read_stub(path):
        read_paths.append(path)
        return frames[path.stem], digests[path.stem]

    def train_stub(X_train, y_train, X_val, y_val, *, artifact_dir):
        assert X_train is frames["X_train"]
        assert X_val is frames["X_val"]
        pd.testing.assert_series_equal(y_train, frames["y_train"]["y_train"])
        pd.testing.assert_series_equal(y_val, frames["y_val"]["y_val"])
        assert artifact_dir == candidate_root / "lightgbm_synthetic"
        return {"synthetic_metric": 1}

    def write_stub(manifest, directory):
        manifests.append(manifest)
        return directory / "manifest.json"

    monkeypatch.setattr(trainer, "read_split", read_stub)
    monkeypatch.setattr(trainer, "run_training_pipeline", train_stub)
    monkeypatch.setattr(trainer, "write_manifest", write_stub)

    if revision_changed:
        with pytest.raises(ValueError, match="source revision changed"):
            trainer.main(split_cutoff_day=split_cutoff_day)
        assert not manifests
        return

    path = trainer.main(split_cutoff_day=split_cutoff_day)

    assert path == candidate_root / "lightgbm_synthetic" / "manifest.json"
    assert read_paths == [
        tmp_path / "lakehouse" / "splits" / f"{name}.parquet" for name in names
    ]
    assert len(manifests) == 1
    manifest = manifests[0]
    assert manifest.git_sha == revision
    expected_inputs = {"split_cutoff_day": split_cutoff_day}
    for name in names:
        key = f"{name.lower()}_parquet"
        expected_inputs[key] = f"lakehouse/splits/{name}.parquet"
        expected_inputs[f"{key}_sha256"] = digests[name]
    assert manifest.inputs == expected_inputs
