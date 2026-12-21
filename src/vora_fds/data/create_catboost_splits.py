"""Create the CatBoost Train and Validation files from the raw training data."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from vora_fds.bundles.create_catboost_bundle import _clean_source_revision
from vora_fds.paths import (
    LAKEHOUSE_RAW_DIR,
    LAKEHOUSE_SPLITS_DIR,
    resolve_pipeline_input,
    workspace_root,
)
from vora_fds.training.catboost_training import (
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    TIME_COLUMN,
    merge_transaction_identity,
    publish_directory,
    sort_by_transaction_time,
    validate_catboost_candidate_splits,
)
from vora_fds.training.run_manifest import file_sha256

PROJECT_ROOT = workspace_root()


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_sha256(source)


def _output_directory(output_dir: Path) -> Path:
    root = PROJECT_ROOT / LAKEHOUSE_SPLITS_DIR
    directory = PROJECT_ROOT / output_dir
    if (
        directory.resolve() != directory
        or directory == root
        or not directory.is_relative_to(root)
    ):
        raise ValueError(
            "Use a new directory under lakehouse/splits/ without symlinks."
        )
    if directory.exists():
        raise FileExistsError(f"Use a new CatBoost split directory: {directory}")
    return directory


def _chronological_cutoffs(times: pd.Series) -> tuple[Any, Any]:
    """Return the first Validation and first Test timestamps of the 70/15/15 split.

    Rows that share a cutoff timestamp all belong to the later split.
    """
    if times.isna().any():
        raise ValueError(f"Every transaction requires {TIME_COLUMN}.")
    ordered = times.sort_values(ignore_index=True)
    train_end = int(len(ordered) * DEFAULT_TRAIN_RATIO)
    validation_end = train_end + int(len(ordered) * DEFAULT_VAL_RATIO)
    if not 0 < train_end < validation_end < len(ordered):
        raise ValueError("Too few transactions for a 70/15/15 split.")
    return ordered.iloc[train_end], ordered.iloc[validation_end]


def create_catboost_splits(
    *, transaction_path: Path, identity_path: Path, output_dir: Path
) -> dict[str, Any]:
    """Write Train and Validation. Only timestamps are read from the Test period."""
    directory = _output_directory(output_dir)
    revision = _clean_source_revision()
    sources = {
        "transaction": resolve_pipeline_input(
            PROJECT_ROOT, LAKEHOUSE_RAW_DIR, transaction_path
        ),
        "identity": resolve_pipeline_input(
            PROJECT_ROOT, LAKEHOUSE_RAW_DIR, identity_path
        ),
    }
    source_sha256 = {name: _sha256(path) for name, path in sources.items()}

    times = pd.read_parquet(sources["transaction"], columns=[TIME_COLUMN])[TIME_COLUMN]
    validation_start, test_start = _chronological_cutoffs(times)
    transactions = pd.read_parquet(
        sources["transaction"], filters=[(TIME_COLUMN, "<", test_start)]
    )
    merged = merge_transaction_identity(
        transactions, pd.read_parquet(sources["identity"])
    )
    merged = sort_by_transaction_time(merged)
    in_train = merged[TIME_COLUMN] < validation_start
    splits = {
        "train": merged[in_train].reset_index(drop=True),
        "validation": merged[~in_train].reset_index(drop=True),
    }
    validate_catboost_candidate_splits(splits["train"], splits["validation"])
    if {name: _sha256(path) for name, path in sources.items()} != source_sha256:
        raise ValueError("Raw training data changed while the splits were created.")

    staging = directory.with_name(f".{directory.name}.{uuid4().hex[:8]}.partial")
    staging.mkdir(parents=True)
    record: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "git_sha": revision,
        "method": "chronological 70/15/15; cutoff ties belong to the later split",
        "sources": {
            name: {
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": source_sha256[name],
            }
            for name, path in sources.items()
        },
    }
    for name, frame in splits.items():
        path = staging / f"{name}.parquet"
        frame.to_parquet(path, engine="pyarrow", index=False)
        record[name] = {
            "path": (directory / path.name).relative_to(PROJECT_ROOT).as_posix(),
            "sha256": _sha256(path),
            "rows": len(frame),
            "first_transaction_dt": frame[TIME_COLUMN].iloc[0].item(),
            "last_transaction_dt": frame[TIME_COLUMN].iloc[-1].item(),
        }
    record["test"] = {
        "status": "sealed",
        "rows": len(times) - len(merged),
        "first_transaction_dt": test_start.item(),
    }
    (staging / "split_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    publish_directory(staging, _output_directory(directory))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transaction-path",
        type=Path,
        default=LAKEHOUSE_RAW_DIR / "train_transaction.parquet",
    )
    parser.add_argument(
        "--identity-path",
        type=Path,
        default=LAKEHOUSE_RAW_DIR / "train_identity.parquet",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=LAKEHOUSE_SPLITS_DIR / "catboost"
    )
    args = parser.parse_args()
    record = create_catboost_splits(
        transaction_path=args.transaction_path,
        identity_path=args.identity_path,
        output_dir=args.output_dir,
    )
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
