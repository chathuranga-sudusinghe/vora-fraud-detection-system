"""Validate the CI test manifest before starting pytest."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def validate_selection(root: Path) -> list[str]:
    manifest = root / "tests" / "ci-selection.txt"
    if manifest.parent.is_symlink() or manifest.is_symlink():
        raise ValueError("The CI test manifest must not traverse symlinks.")

    selection = []
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue

        path = Path(entry)
        if (
            path.is_absolute()
            or path.as_posix() != entry
            or ".." in path.parts
            or path.parts[:2] not in {("tests", "unit"), ("tests", "integration")}
            or any(not part.isidentifier() for part in path.parts[:-1])
            or not path.name.startswith("test_")
            or not path.stem.isidentifier()
            or path.suffix != ".py"
        ):
            raise ValueError(f"Invalid CI test path: {entry}")
        if entry in seen:
            raise ValueError(f"Duplicate CI test path: {entry}")
        if any((root / component).is_symlink() for component in (path, *path.parents)):
            raise ValueError(f"CI test path must not traverse symlinks: {entry}")
        if not (root / path).is_file():
            raise ValueError(f"CI test file does not exist: {entry}")

        seen.add(entry)
        selection.append(entry)

    if not selection:
        raise ValueError("The CI test manifest contains no tests.")
    return selection


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    scratch = root / "tmp" / "ci"
    try:
        selection = validate_selection(root)
        if scratch.is_symlink() or scratch.parent.is_symlink():
            raise ValueError("CI test output must not traverse symlinks.")
        subprocess.run(
            ["git", "check-ignore", "-q", "--", "tmp/ci/example"],
            cwd=root,
            check=True,
        )
        scratch.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=scratch))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Cannot start CI tests: {error}", file=sys.stderr)
        return 2

    print(f"CI test scratch directory: {run_dir.relative_to(root)}", flush=True)
    environment = os.environ.copy()
    environment.pop("PYTEST_ADDOPTS", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "--basetemp",
            str(run_dir / "pytest"),
            *selection,
        ],
        cwd=root,
        env=environment,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
