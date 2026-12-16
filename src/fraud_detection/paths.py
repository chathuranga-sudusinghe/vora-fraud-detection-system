"""Resolve paths for repository commands and installed services."""

from pathlib import Path


def workspace_root() -> Path:
    """Use the checkout for editable source and the working directory in images."""
    package_dir = Path(__file__).resolve().parent
    source_dir = package_dir.parent
    if source_dir.name == "src" and (source_dir.parent / "pyproject.toml").is_file():
        return source_dir.parent
    return Path.cwd()
