# ml/utils/run_manifest.py

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import file_digest
from io import BufferedReader, BytesIO
from pathlib import Path
from typing import Any

import numpy as np


# Convert numpy types → Python native types
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


# Calculate SHA256 hash of a file
def file_sha256(source: BufferedReader | BytesIO) -> str:
    return file_digest(source, "sha256").hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_sha256(source)


# Get Git commit SHA
def get_git_sha(project_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:  # noqa: BLE001 - Callers handle unavailable Git provenance.
        return None


# Generate pipeline run id
def new_run_id(prefix: str = "run") -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}"


@dataclass
class RunManifest:
    run_id: str
    created_utc: str
    git_sha: str | None
    stage: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    metrics: dict[str, Any]


# Write manifest.json
def write_manifest(manifest: RunManifest, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_dict = _json_safe(asdict(manifest))

    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest_dict, indent=2, sort_keys=True))

    return path


# Build training manifest
def build_training_manifest(
    project_root: Path,
    run_id: str,
    git_sha: str,
    split_inputs: dict[str, tuple[Path, str]],
    split_cutoff_day: int | None,
    model_path: Path,
    metrics: dict[str, Any],
    extra_outputs: dict[str, Any] | None = None,
) -> RunManifest:

    created = datetime.now(UTC).isoformat()
    inputs: dict[str, Any] = {"split_cutoff_day": split_cutoff_day}
    for name, (path, digest) in split_inputs.items():
        inputs[name] = path.relative_to(project_root).as_posix()
        inputs[f"{name}_sha256"] = digest

    outputs = {
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
    }

    if extra_outputs:
        outputs.update(extra_outputs)

    return RunManifest(
        run_id=run_id,
        created_utc=created,
        git_sha=git_sha,
        stage="training",
        inputs=inputs,
        outputs=outputs,
        metrics=metrics,
    )


# Build batch inference manifest
def build_batch_manifest(
    project_root: Path,
    run_id: str,
    stage: str,
    curated_parquet: Path,
    predictions_parquet: Path,
    model_path: Path,
    *,
    model_version: str,
    model_sha256: str,
    extra_inputs: dict[str, Any] | None = None,
) -> RunManifest:

    created = datetime.now(UTC).isoformat()
    git_sha = get_git_sha(project_root)

    inputs = {
        "curated_parquet": str(curated_parquet),
        "curated_parquet_sha256": _file_sha256(curated_parquet)
        if curated_parquet.exists()
        else None,
    }

    if extra_inputs:
        inputs.update(extra_inputs)

    outputs = {
        "predictions_parquet": str(predictions_parquet),
        "predictions_exists": predictions_parquet.exists(),
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
        "model_version": model_version,
        "model_sha256": model_sha256,
    }

    return RunManifest(
        run_id=run_id,
        created_utc=created,
        git_sha=git_sha,
        stage=stage,
        inputs=inputs,
        outputs=outputs,
        metrics={},
    )
