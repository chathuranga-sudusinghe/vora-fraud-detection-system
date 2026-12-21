"""Back up the v0.5.0 CatBoost candidate using its recorded checksums."""

import re
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile, rmtree

from vora_fds.paths import workspace_root
from vora_fds.serving.model_bundles import (
    CATBOOST_BUNDLE_DIR,
    CATBOOST_BUNDLE_FILES,
)

MODEL_VERSION = "catboost-v0.5.0-20261220T090609Z-f1302bc5"
CHECKSUM_RECORD = Path("docs/evidence/v0.5.0-catboost.sha256")


def _read_checksums(record: str) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in record.splitlines():
        digest, _, name = line.partition("  ")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or name in checksums:
            raise ValueError(
                "Invalid or duplicate entry in the release checksum record."
            )
        checksums[name] = digest
    if checksums.keys() != {*CATBOOST_BUNDLE_FILES.values(), "manifest.json"}:
        raise ValueError(
            "The release checksum record must list the seven bundle files."
        )
    return checksums


def _verify(directory: Path, checksums: dict[str, str]) -> None:
    for name, expected in checksums.items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular bundle file: {path}")
        with path.open("rb") as artifact:
            actual = file_digest(artifact, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def backup_candidate(root: Path) -> Path:
    models = root / CATBOOST_BUNDLE_DIR.parent
    source = models / MODEL_VERSION
    target = models / "rollback" / MODEL_VERSION
    record_path = root / CHECKSUM_RECORD
    for path in (source, target, record_path):
        if path.resolve() != path:
            raise ValueError(f"Backup paths must not traverse symlinks: {path}")

    record = record_path.read_text(encoding="utf-8")
    checksums = _read_checksums(record)
    if target.exists():
        _verify(target, checksums)
        return target

    _verify(source, checksums)
    target.mkdir(mode=0o700, parents=True)
    try:
        for name in checksums:
            copyfile(source / name, target / name).chmod(0o600)
        _verify(target, checksums)
        (target / "SHA256SUMS").write_text(record, encoding="utf-8")
    except (OSError, ValueError, KeyboardInterrupt):
        rmtree(target)
        raise
    return target


def main() -> int:
    root = workspace_root()
    try:
        target = backup_candidate(root)
    except (OSError, ValueError) as error:
        raise SystemExit(f"CatBoost backup failed: {error}") from error
    print(f"Verified seven bundle files in {target.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
