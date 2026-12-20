"""Resolve paths for repository commands and installed services."""

from pathlib import Path

LAKEHOUSE_RAW_DIR = Path("lakehouse/raw")
LAKEHOUSE_SPLITS_DIR = Path("lakehouse/splits")


def workspace_root() -> Path:
    """Use the checkout for editable source and the working directory in images."""
    package_dir = Path(__file__).resolve().parent
    source_dir = package_dir.parent
    if source_dir.name == "src" and (source_dir.parent / "pyproject.toml").is_file():
        return source_dir.parent
    return Path.cwd()


def resolve_pipeline_input(project_root: Path, directory: Path, path: Path) -> Path:
    """Accept a file directly or transitively under the prescribed input directory."""
    source = project_root / path
    resolved = source.resolve()
    if source != resolved or not resolved.is_relative_to(project_root / directory):
        raise ValueError(f"Input must be a file under {directory}/ without symlinks.")
    if not resolved.is_file():
        raise FileNotFoundError(f"Input file does not exist: {resolved}")
    return resolved
