"""Publish a local Parquet snapshot from a purpose-built transaction batch."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from fraud_detection.paths import resolve_pipeline_input, workspace_root

DATASET_ID = "validated_transactions"
MANIFEST_VERSION = 1
SCHEMA_VERSION = 1
RULES_VERSION = 1
MANIFEST_NAME = "manifest.json"
PARQUET_NAME = "transactions.parquet"
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])"
)
INPUT_FIELDS = {"source_id", "event_id", "event_time", "amount"}
SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("event_id", pa.string(), nullable=False),
        pa.field("event_time", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("ingested_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("amount", pa.decimal128(18, 2), nullable=False),
    ]
)


class SnapshotError(ValueError):
    """A snapshot failure with a message safe to expose to the CLI."""


@dataclass(frozen=True)
class Transaction:
    source_id: str
    event_id: str
    event_time: datetime
    amount: Decimal


def _valid_token(value: object) -> bool:
    return isinstance(value, str) and TOKEN.fullmatch(value) is not None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _parse_transaction(line: bytes) -> Transaction:
    try:
        record = json.loads(
            line.decode("utf-8"),
            parse_int=Decimal,
            parse_float=Decimal,
            object_pairs_hook=_unique_object,
        )
    except (ValueError, InvalidOperation, RecursionError):
        raise SnapshotError("invalid_json") from None

    if not isinstance(record, dict):
        raise SnapshotError("invalid_fields")
    if not _valid_token(record.get("source_id")) or not _valid_token(
        record.get("event_id")
    ):
        raise SnapshotError("invalid_identity")
    if record.keys() != INPUT_FIELDS:
        raise SnapshotError("invalid_fields")

    raw_time = record["event_time"]
    if not isinstance(raw_time, str) or not TIMESTAMP.fullmatch(raw_time):
        raise SnapshotError("invalid_event_time")
    try:
        event_time = datetime.fromisoformat(raw_time).astimezone(UTC)
    except (ValueError, OverflowError):
        raise SnapshotError("invalid_event_time") from None

    amount = record["amount"]
    if not isinstance(amount, Decimal) or not amount.is_finite():
        raise SnapshotError("invalid_amount")
    with localcontext() as context:
        context.prec = 18
        try:
            normalized = amount.quantize(Decimal("0.01"))
        except InvalidOperation:
            raise SnapshotError("invalid_amount") from None
    if normalized != amount:
        raise SnapshotError("invalid_amount")
    if normalized.is_zero():
        normalized = normalized.copy_abs()
    return Transaction(record["source_id"], record["event_id"], event_time, normalized)


def _validate_batch(payload: bytes) -> tuple[list[Transaction], dict[str, object]]:
    groups: dict[tuple[str, str], Counter[Transaction]] = {}
    rejected: Counter[str] = Counter()
    lines = payload.removesuffix(b"\n").split(b"\n") if payload else []
    for line in lines:
        try:
            event = _parse_transaction(line)
        except SnapshotError as error:
            rejected[str(error)] += 1
            continue
        groups.setdefault((event.source_id, event.event_id), Counter())[event] += 1

    accepted = []
    redeliveries = 0
    for _, group in sorted(groups.items()):
        if len(group) > 1:
            rejected["conflicting_event"] += group.total()
            continue
        event, count = next(iter(group.items()))
        accepted.append(event)
        redeliveries += count - 1

    return accepted, {
        "input": len(lines),
        "accepted": len(accepted),
        "discarded_redeliveries": redeliveries,
        "rejected": rejected.total(),
        "rejections_by_reason": dict(rejected),
    }


def _time_bounds(table: pa.Table) -> dict[str, dict[str, str | None]]:
    bounds = {}
    for name in ("event_time", "ingested_at"):
        timestamps = table[name].to_pylist()
        bounds[name] = {
            "min": min(timestamps).isoformat() if timestamps else None,
            "max": max(timestamps).isoformat() if timestamps else None,
        }
    return bounds


def _describe_output(path: Path, table: pa.Table) -> dict[str, object]:
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": PARQUET_NAME, "sha256": checksum, "rows": table.num_rows}


def _sync_path(path: Path, *, directory: bool = False) -> None:
    flags = os.O_RDONLY | os.O_NOFOLLOW
    if directory:
        flags |= os.O_DIRECTORY
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _verify_snapshot(
    directory: Path,
    identity: dict[str, object],
    events: list[Transaction],
) -> None:
    manifest_path = directory / MANIFEST_NAME
    parquet_path = directory / PARQUET_NAME
    if directory.is_symlink() or any(
        path.is_symlink() or not path.is_file()
        for path in (manifest_path, parquet_path)
    ):
        raise SnapshotError("Snapshot is missing regular manifest or Parquet files")

    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except (ValueError, RecursionError):
        raise SnapshotError("Snapshot manifest is invalid") from None
    if (
        not isinstance(manifest, dict)
        or any(manifest.get(key) != value for key, value in identity.items())
        or not _valid_token(manifest.get("run_id"))
        or not _valid_token(manifest.get("transformation_revision"))
    ):
        raise SnapshotError("Snapshot manifest does not match the batch contract")

    with pq.ParquetFile(parquet_path) as parquet:
        table = parquet.read()
    if table.schema != SCHEMA:
        raise SnapshotError(
            "Snapshot Parquet schema does not match the transaction schema"
        )
    expected_rows = [
        (event.source_id, event.event_id, event.event_time, event.amount)
        for event in events
    ]
    actual_rows = [
        (row["source_id"], row["event_id"], row["event_time"], row["amount"])
        for row in table.drop(["ingested_at"]).to_pylist()
    ]
    ingestion_times = table["ingested_at"]
    if (
        actual_rows != expected_rows
        or ingestion_times.null_count
        or len(set(ingestion_times.to_pylist())) > 1
        or manifest.get("output") != _describe_output(parquet_path, table)
        or manifest.get("time_bounds") != _time_bounds(table)
    ):
        raise SnapshotError(
            "Snapshot Parquet data does not match the batch or manifest"
        )


def publish_snapshot(
    input_file: Path,
    output_root: Path,
    *,
    input_source: str,
    source_version: str,
    transformation_revision: str,
) -> Path:
    """Return the committed manifest path for a batch in the checkout's tmp directory."""
    root = workspace_root().resolve()
    input_file = resolve_pipeline_input(root, Path("tmp"), input_file)
    output_root = root / output_root
    if (
        output_root != output_root.resolve()
        or not output_root.is_relative_to(root / "tmp")
        or output_root == root / "tmp"
        or not output_root.is_dir()
    ):
        raise SnapshotError(
            "Output root must be an existing directory below tmp/ without symlinks"
        )
    if not all(
        _valid_token(value)
        for value in (input_source, source_version, transformation_revision)
    ):
        raise SnapshotError(
            "Source identity, source version, and revision must be valid tokens"
        )

    payload = input_file.read_bytes()
    source = {
        "id": input_source,
        "version": source_version,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    snapshot_key = {
        "dataset_id": DATASET_ID,
        "source": source,
        "schema_version": SCHEMA_VERSION,
        "rules_version": RULES_VERSION,
    }
    snapshot_id = hashlib.sha256(
        json.dumps(snapshot_key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    events, counts = _validate_batch(payload)
    identity = {
        **snapshot_key,
        "snapshot_id": snapshot_id,
        "manifest_version": MANIFEST_VERSION,
        "counts": counts,
    }

    committed = output_root / snapshot_id
    if committed.exists() or committed.is_symlink():
        _verify_snapshot(committed, identity, events)
        _sync_path(output_root, directory=True)
        return committed / MANIFEST_NAME

    # Persist the entries for a caller-created output root and its ancestors.
    for parent in output_root.parents:
        _sync_path(parent, directory=True)
        if parent == root:
            break

    ingested_at = datetime.now(UTC)
    table = pa.Table.from_pylist(
        [
            {
                "source_id": event.source_id,
                "event_id": event.event_id,
                "event_time": event.event_time,
                "ingested_at": ingested_at,
                "amount": event.amount,
            }
            for event in events
        ],
        schema=SCHEMA,
    )
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_root))
    parquet_path = staging / PARQUET_NAME
    pq.write_table(table, parquet_path, compression="snappy")
    manifest = {
        **identity,
        "transformation_revision": transformation_revision,
        "run_id": uuid4().hex,
        "time_bounds": _time_bounds(table),
        "output": _describe_output(parquet_path, table),
    }
    manifest_path = staging / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _verify_snapshot(staging, identity, events)
    _sync_path(parquet_path)
    _sync_path(manifest_path)
    _sync_path(staging, directory=True)
    staging.rename(committed)
    _sync_path(output_root, directory=True)
    return committed / MANIFEST_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input-source", required=True)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--transformation-revision", required=True)
    args = parser.parse_args()
    try:
        manifest = publish_snapshot(
            args.input,
            args.output_root,
            input_source=args.input_source,
            source_version=args.source_version,
            transformation_revision=args.transformation_revision,
        )
    except SnapshotError as error:
        parser.exit(1, f"Snapshot publication failed: {error}\n")
    except (OSError, ValueError, pa.ArrowException):
        parser.exit(
            1,
            "Snapshot publication failed: check the input, output, and snapshot files\n",
        )
    print(manifest.relative_to(workspace_root().resolve()))


if __name__ == "__main__":
    main()
