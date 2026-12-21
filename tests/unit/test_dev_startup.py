import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from vora_fds.serving import dev


@pytest.mark.parametrize(
    ("configured_mode", "expected_mode"),
    [(None, "catboost-only"), ("dual", "dual")],
)
def test_dev_launcher_configures_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    configured_mode: str | None,
    expected_mode: str,
) -> None:
    app_file = tmp_path / "src/vora_fds/serving/main.py"
    app_file.parent.mkdir(parents=True)
    app_file.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FDS_SCORING_MODE", configured_mode or expected_mode)
    if configured_mode is None:
        monkeypatch.delenv("FDS_SCORING_MODE")
    run = Mock()
    monkeypatch.setattr(dev.uvicorn, "run", run)

    dev.main()

    assert os.environ["FDS_SCORING_MODE"] == expected_mode
    run.assert_called_once_with(
        "vora_fds.serving.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[str(tmp_path / "src")],
    )


def test_dev_launcher_rejects_a_directory_without_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(dev.uvicorn, "run", run)

    with pytest.raises(SystemExit, match="repository root"):
        dev.main()
    run.assert_not_called()
