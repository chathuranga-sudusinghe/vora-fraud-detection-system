from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from vora_fds.paths import workspace_root

# detect project root safely
PROJECT_ROOT = workspace_root()

METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"
METRICS_FILE = METRICS_DIR / "api_metrics.jsonl"


def log_api_metric(event: dict[str, Any]) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "ts_utc": datetime.now(UTC).isoformat(),
        **event,
    }

    with METRICS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")
