"""Start the local API from the repository root with source reload enabled."""

import os
from pathlib import Path

import uvicorn


def main() -> None:
    source = Path.cwd() / "src"
    if not (source / "vora_fds/serving/main.py").is_file():
        raise SystemExit("Run vora-fds-dev from the repository root.")

    os.environ.setdefault("FDS_SCORING_MODE", "catboost-only")
    uvicorn.run(
        "vora_fds.serving.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[str(source)],
    )
