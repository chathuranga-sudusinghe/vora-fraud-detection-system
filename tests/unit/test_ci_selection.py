from pathlib import Path

import pytest

from scripts.run_ci_tests import main, validate_selection


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    for folder in ("unit", "integration", "model_integration"):
        test_dir = tmp_path / "tests" / folder
        test_dir.mkdir(parents=True)
        (test_dir / "test_example.py").write_text(
            "# synthetic test file\n", encoding="utf-8"
        )
    return tmp_path


def write_manifest(root: Path, *entries: str) -> None:
    (root / "tests/ci-selection.txt").write_text("\n".join(entries), encoding="utf-8")


def test_accepts_explicit_test_paths(checkout: Path) -> None:
    paths = ["tests/unit/test_example.py", "tests/integration/test_example.py"]
    write_manifest(checkout, "# Review selection", "", *paths)
    assert validate_selection(checkout) == paths


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (["", "# No entries"], "contains no tests"),
        (["tests/unit/test_example.py"] * 2, "Duplicate"),
        (["tests/integration/test_missing.py"], "does not exist"),
        (["tests/model_integration/test_example.py"], "Invalid"),
        (["tests/unit/../model_integration/test_example.py"], "Invalid"),
        (["tests/unit"], "Invalid"),
        (["tests/unit/test_*.py"], "Invalid"),
        (["/tests/unit/test_example.py"], "Invalid"),
    ],
)
def test_rejects_invalid_entries(
    checkout: Path, entries: list[str], message: str
) -> None:
    write_manifest(checkout, *entries)
    with pytest.raises(ValueError, match=message):
        validate_selection(checkout)


@pytest.mark.parametrize("link_type", ["file", "parent"])
def test_rejects_symlinked_paths(checkout: Path, link_type: str) -> None:
    test_dir = checkout / "tests/unit"
    if link_type == "file":
        link = test_dir / "test_link.py"
        link.symlink_to(test_dir / "test_example.py")
    else:
        link_dir = test_dir / "linked"
        link_dir.symlink_to(
            checkout / "tests/model_integration", target_is_directory=True
        )
        link = link_dir / "test_example.py"
    write_manifest(checkout, link.relative_to(checkout).as_posix())
    with pytest.raises(ValueError, match="symlinks"):
        validate_selection(checkout)


def test_invalid_selection_stops_before_subprocess(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(checkout, "tests/model_integration/test_example.py")
    monkeypatch.setattr(
        "scripts.run_ci_tests.__file__", str(checkout / "scripts/run_ci_tests.py")
    )

    def unexpected_subprocess(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid selection must stop before starting a subprocess.")

    monkeypatch.setattr("scripts.run_ci_tests.subprocess.run", unexpected_subprocess)
    assert main() == 2
