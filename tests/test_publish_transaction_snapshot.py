"""Synthetic batch, replay, and local publication checks."""

import hashlib
import json
import sys
from datetime import UTC
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from vora_fds.data import publish_transaction_snapshot as snapshot


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(snapshot, "workspace_root", lambda: tmp_path)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    output = scratch / "snapshots"
    output.mkdir()
    return scratch, output


def event(event_id, *, source_id="synthetic-shop", amount="1.00", event_time=None):
    event_time = event_time or "2026-01-01T10:30:00Z"
    return (
        f'{{"source_id":"{source_id}","event_id":"{event_id}",'
        f'"amount":{amount},"event_time":"{event_time}"}}'
    )


def write_batch(scratch, rows, name="batch.jsonl"):
    source = scratch / name
    source.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
    return source


def publish(source, output, **overrides):
    options = {
        "input_source": "synthetic-batch",
        "source_version": "v1",
        "transformation_revision": "synthetic-test",
        **overrides,
    }
    return snapshot.publish_snapshot(source, output, **options)


def inspect(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with pq.ParquetFile(manifest_path.parent / manifest["output"]["path"]) as parquet:
        assert parquet.schema_arrow == snapshot.SCHEMA
        for index in range(parquet.metadata.num_row_groups):
            group = parquet.metadata.row_group(index)
            assert all(
                group.column(column).compression == "SNAPPY"
                for column in range(group.num_columns)
            )
        return manifest, parquet.read().to_pylist()


def test_cli_publishes_valid_rows_and_reconciles_counts(workspace, monkeypatch, capsys):
    scratch, output = workspace
    rows = [
        event("private-valid-2"),
        event("private-valid-1"),
        event("private-valid-1", amount="1.0", event_time="2026-01-01T11:30:00+01:00"),
        event("private-valid-1", amount='"invalid"'),
        event("private-valid-1", source_id="another-shop"),
        event("private-conflict"),
        event("private-conflict"),
        event("private-conflict", amount="2.00"),
        '{"source_id":"synthetic-shop"}',
        event("private-timestamp", event_time="2026-01-01T10:30:00"),
        event("private-extra")[:-1] + ',"extra":7}',
        '{"invalid JSON"',
    ]
    source = write_batch(scratch, rows)
    original = source.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "publish_transaction_snapshot",
            "--input",
            "tmp/batch.jsonl",
            "--output-root",
            "tmp/snapshots",
            "--input-source",
            "synthetic-batch",
            "--source-version",
            "v1",
            "--transformation-revision",
            "synthetic-test",
        ],
    )
    snapshot.main()
    logs = capsys.readouterr()
    manifest_path = scratch.parent / logs.out.strip()
    manifest, accepted = inspect(manifest_path)
    assert manifest["manifest_version"] == 1
    assert manifest["snapshot_id"] == manifest_path.parent.name
    assert manifest["source"]["id"] == "synthetic-batch"
    assert manifest["source"]["version"] == "v1"
    assert manifest["transformation_revision"] == "synthetic-test"
    assert source.read_bytes() == original
    assert manifest["counts"] == {
        "input": 12,
        "accepted": 3,
        "discarded_redeliveries": 1,
        "rejected": 8,
        "rejections_by_reason": {
            "conflicting_event": 3,
            "invalid_amount": 1,
            "invalid_event_time": 1,
            "invalid_fields": 1,
            "invalid_identity": 1,
            "invalid_json": 1,
        },
    }
    assert [(row["source_id"], row["event_id"]) for row in accepted] == [
        ("another-shop", "private-valid-1"),
        ("synthetic-shop", "private-valid-1"),
        ("synthetic-shop", "private-valid-2"),
    ]
    assert {row["amount"] for row in accepted} == {Decimal("1.00")}
    assert all(row["event_time"].utcoffset() == UTC.utcoffset(None) for row in accepted)
    assert all(
        row["ingested_at"].utcoffset() == UTC.utcoffset(None) for row in accepted
    )
    for clock in ("event_time", "ingested_at"):
        timestamp = accepted[0][clock].isoformat()
        assert manifest["time_bounds"][clock] == {"min": timestamp, "max": timestamp}
    assert "private-" not in manifest_path.read_text(encoding="utf-8")
    assert "private-" not in logs.out + logs.err

    shuffled = write_batch(scratch, list(reversed(rows)), "shuffled.jsonl")
    second, shuffled_rows = inspect(publish(shuffled, output))
    assert second["snapshot_id"] != manifest["snapshot_id"]
    assert second["counts"] == manifest["counts"]
    assert [
        {key: value for key, value in row.items() if key != "ingested_at"}
        for row in shuffled_rows
    ] == [
        {key: value for key, value in row.items() if key != "ingested_at"}
        for row in accepted
    ]


def test_replay_preserves_the_original_and_keys_rule_and_source_changes(
    workspace, monkeypatch
):
    scratch, output = workspace
    source = write_batch(scratch, [event("transaction")])
    manifest_path = publish(source, output)
    committed = manifest_path.read_bytes()
    parquet = manifest_path.parent / snapshot.PARQUET_NAME
    original_checksum = hashlib.sha256(parquet.read_bytes()).hexdigest()

    assert (
        publish(source, output, transformation_revision="another-revision")
        == manifest_path
    )
    assert committed == manifest_path.read_bytes()
    assert hashlib.sha256(parquet.read_bytes()).hexdigest() == original_checksum
    assert json.loads(committed)["output"]["sha256"] == original_checksum
    assert publish(source, output, source_version="source-revision-2") != manifest_path
    monkeypatch.setattr(snapshot, "RULES_VERSION", snapshot.RULES_VERSION + 1)
    assert publish(source, output) != manifest_path


def test_interruption_before_rename_and_after_commit(workspace, monkeypatch):
    scratch, output = workspace
    previous = publish(write_batch(scratch, [event("older")]), output)
    previous_bytes = previous.read_bytes()
    source = write_batch(scratch, [event("newer")])
    original_rename = Path.rename
    committed_glob = f"[0-9a-f]*/{snapshot.MANIFEST_NAME}"

    def fail_before_rename(staging, target):
        assert staging.name.startswith(".staging-")
        assert (staging / snapshot.MANIFEST_NAME).is_file()
        assert (staging / snapshot.PARQUET_NAME).is_file()
        assert not target.exists()
        raise OSError("synthetic interruption before rename")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_before_rename)
        with pytest.raises(OSError, match="before rename"):
            publish(source, output)
    assert list(output.glob(committed_glob)) == [previous]
    assert inspect(previous)[1][0]["event_id"] == "older"
    assert previous.read_bytes() == previous_bytes

    def fail_after_rename(staging, target):
        original_rename(staging, target)
        raise OSError("synthetic interruption after rename")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_after_rename)
        with pytest.raises(OSError, match="after rename"):
            publish(source, output)

    (new_manifest,) = set(output.glob(committed_glob)) - {previous}
    new_bytes = new_manifest.read_bytes()
    assert publish(source, output) == new_manifest
    assert new_manifest.read_bytes() == new_bytes
    assert inspect(new_manifest)[1][0]["event_id"] == "newer"
    assert previous.read_bytes() == previous_bytes
    assert len(list(output.glob(".staging-*"))) == 1
    assert set(output.glob(committed_glob)) == {previous, new_manifest}


def test_replay_fails_closed_if_the_parquet_checksum_disagrees(workspace):
    scratch, output = workspace
    source = write_batch(scratch, [event("transaction")])
    manifest_path = publish(source, output)
    manifest, _ = inspect(manifest_path)
    manifest["output"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(snapshot.SnapshotError, match="does not match"):
        publish(source, output)
    assert list(output.glob(".staging-*")) == []


@pytest.mark.parametrize("rows", [[], [event("malformed", amount="0.001")]])
def test_zero_accepted_rows_keep_the_schema_and_have_null_time_bounds(workspace, rows):
    scratch, output = workspace
    manifest, accepted = inspect(publish(write_batch(scratch, rows), output))
    assert manifest["output"]["rows"] == manifest["counts"]["accepted"] == 0
    assert manifest["counts"]["input"] == manifest["counts"]["rejected"] == len(rows)
    assert manifest["time_bounds"] == {
        "event_time": {"min": None, "max": None},
        "ingested_at": {"min": None, "max": None},
    }
    assert accepted == []


def test_rejects_paths_outside_tmp_and_symlinks(workspace):
    scratch, output = workspace
    source = write_batch(scratch, [event("transaction")])
    outside = scratch.parent / "outside"
    outside.mkdir()
    linked_input = scratch / "linked.jsonl"
    linked_input.symlink_to(source)
    linked_output = scratch / "linked-output"
    linked_output.symlink_to(output, target_is_directory=True)

    with pytest.raises(ValueError, match="without symlinks"):
        publish(linked_input, output)
    for invalid_output in (outside, linked_output):
        with pytest.raises(snapshot.SnapshotError, match="Output root"):
            publish(source, invalid_output)
    assert not list(output.iterdir())
