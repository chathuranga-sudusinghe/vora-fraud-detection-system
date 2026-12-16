# Local development with Docker Compose

For v1.0.0 scope and acceptance criteria, see the [MVP release plan](../planning/mvp-plan.md). The setup below describes the existing implementation.

## Purpose

This document describes the existing local Docker Compose foundation for Vora Fraud Detection System.

The local stack includes:

- FastAPI service serving `fraud_detection.serving.main:app`
- Kafka broker
- Kafka UI

The current Compose stack has no Airflow runtime. See the [v1.0.0 event processing and orchestration plan](../planning/event-processing-and-orchestration.md) for the Kafka consumer and Airflow setup.

## Local Python environment

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/) in
WSL and run the commands from the repository root with the committed `uv.lock`.

For a clean rebuild, deactivate the old environment and move it into the
repository's ignored `tmp/` directory before creating the new one. If `.venv`
is already set up with the `(FDS)` prompt, start at `uv sync`.

```bash
uv venv --python 3.12 --prompt FDS .venv
uv sync --locked --python 3.12
source .venv/bin/activate
python --version
uv pip check --python .venv/bin/python
```

The Bash prompt displays `(FDS)` after activation. The default install includes
pytest, Ruff, and mypy. Use `uv sync --locked --python 3.12 --group offline` when
the authorized workflow needs Parquet preparation or XGBoost comparison tooling.
The Owner's full pytest suite also needs this group for its Parquet checks.

### Verify a clean package install

Run the non-editable install from a temporary copy of the package sources.
This keeps setuptools build output, package metadata, and the test environment
under the repository's ignored `tmp/` directory.

```bash
(
  set -euo pipefail
  git check-ignore -v -- tmp/example
  mkdir -p tmp
  fds_check_dir="$(mktemp -d "$PWD/tmp/issue-99-install.XXXXXX")"
  mkdir -p "$fds_check_dir/source" "$fds_check_dir/scratch"
  tar --exclude='__pycache__' --exclude='*.egg-info' -cf - \
    pyproject.toml uv.lock README.md LICENSE src/fraud_detection src/ml \
    | tar -xf - -C "$fds_check_dir/source"

  export UV_PROJECT_ENVIRONMENT="$fds_check_dir/.venv"
  export UV_CACHE_DIR="$fds_check_dir/uv-cache"
  export TMPDIR="$fds_check_dir/scratch"

  cd "$fds_check_dir/source"
  uv sync --locked --python 3.12 --no-editable --no-python-downloads
  uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"

  cd "$fds_check_dir"
  "$UV_PROJECT_ENVIRONMENT/bin/python" -I -B - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

from fraud_detection.features.catboost_features import CatBoostFeatureTransformer
from fraud_detection.features.lightgbm_features import FraudFeatureEngineeringEngine
from ml.training.feature_engineering import FraudFeatureEngineeringEngine as LegacyLightGBM
from ml.training.feature_engineering_v2 import FeatureEngineeringV2

assert sys.version_info[:2] == (3, 12)
for name in (
    "fraud_detection.serving.main",
    "fraud_detection.serving.streaming.consumer",
    "fraud_detection.bundles.create_catboost_bundle",
):
    spec = find_spec(name)
    assert spec and spec.origin and "site-packages" in Path(spec.origin).parts, name

assert LegacyLightGBM is FraudFeatureEngineeringEngine
assert FeatureEngineeringV2 is CatBoostFeatureTransformer
print("Python 3.12, installed entry points, and both rollback imports verified")
PY
)
```

### Model-free checks

Run the same checks as CI from the repository root with the locked environment.

```bash
uv run --locked python -c 'from kafka import KafkaAdminClient, KafkaConsumer, KafkaProducer'
uv run --locked ruff check tests/test_api_contract.py
uv run --locked ruff format --check tests/test_api_contract.py
MYPYPATH=src uv run --locked mypy --explicit-package-bases --follow-imports=silent src/fraud_detection/serving/main.py tests/test_api_contract.py
uv run --locked pytest tests/test_api_contract.py tests/test_grafana_dashboard.py
```

The Kafka import check needs no broker. The API tests substitute predictor stubs
before loading the application. The Owner runs the full pytest suite and checks
that use project models or data.

### Build both images

Run these builds from the repository root in an approved Docker environment.
The images use Python 3.12 and install runtime dependencies from `uv.lock`.

```bash
docker build -t vora-fraud-detection-api:py312 -f deploy/docker/api.Dockerfile .
docker build -t vora-fraud-detection-streaming:py312 -f deploy/docker/streaming.Dockerfile .
```

## Services

| Service | Purpose | Local port |
| --- | --- | --- |
| `api` | FastAPI fraud prediction API | `8000` |
| `kafka` | Local single-node Kafka broker | `9092`, `29092` |
| `kafka-ui` | Browser UI for local Kafka inspection | `8080` |

## Artifact Availability

| Checkout path | Container path | Purpose |
| --- | --- | --- |
| `artifacts/models/` | `/app/artifacts/models` | Read-only serving location for new bundles |
| `model_artifacts/` | `/app/model_artifacts` | Read-only location for existing LightGBM and legacy CatBoost bundles |
| `artifacts/metrics/` | `/app/artifacts/metrics` | Writable API metrics |

The CatBoost predictor uses the new bundle in `artifacts/models/catboost/` when
that directory exists. A partial bundle fails to load. When the directory is
absent, the predictor selects the legacy bundle in `model_artifacts/`.

For an Owner-run reproduction, use `python -m fraud_detection.bundles.create_catboost_bundle --write-artifacts --output-dir <run-directory>/bundle`
with a fresh run directory under `tmp/`. The new bundle has purpose-based
filenames and serializes the transformer from `fraud_detection.features.catboost_features`.
Place only an accepted serving bundle in `artifacts/models/catboost/`.
New bundles written with the canonical filenames use a distinct `catboost-...`
model version. After training, the Owner can verify the resulting directory
with `python -m fraud_detection.bundles.validate_catboost_bundle --artifact-dir <run-directory>/bundle`.
This check loads the model and transformer and compares their feature order
with the bundle metadata. The earlier ZIP validation command remains available
for historical bundles.

### LightGBM feature-contract reconciliation

The historical LightGBM bundle keeps its 445-feature schema and existing
transform behavior. A fresh fit includes the five training-derived UID
aggregates before freezing the ordered schema. It excludes both UID time
deltas because one depends on a future transaction and the scoring request
does not provide verified prior-transaction history for the other. Compare
ordered columns and dtypes on the approved inputs before accepting any rebuilt
candidate. The earlier 438-feature observation applies to the historical
reproduction recorded in the [feature-contract evidence](../evidence/feature-contract-reconciliation.md).

The Owner-run LightGBM training command writes a distinct candidate under
`artifacts/models/lightgbm/<run-id>/`. The API continues to use the existing
LightGBM serving bundle until a candidate and its compatibility checks are
approved. This LightGBM check is separate from the CatBoost rollback contract.

## Start The Stack

From the repository root:

```bash
docker compose up --build
```

Run in the background:

```bash
docker compose up --build -d
```

Check running services:

```bash
docker compose ps
```

Inspect recent API logs:

```bash
docker compose logs api --tail 100
```

Stop the stack:

```bash
docker compose down
```

Stop the stack and remove the Kafka volume:

```bash
docker compose down -v
```

## Local URLs

FastAPI:

```text
http://localhost:8000
```

Kafka UI:

```text
http://localhost:8080
```

Prometheus-compatible metrics endpoint:

```text
http://localhost:8000/metrics/
```

Note: `/metrics` may redirect to `/metrics/`.

## Smoke Test Commands

Health:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"healthy"}
```

Model v1 prediction endpoint:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"data\":{\"TransactionDT\":86400,\"TransactionAmt\":100.0,\"card1\":1234,\"card2\":111,\"card3\":150,\"card4\":\"visa\",\"addr1\":100}}"
```

Expected v1 response fields:

```text
fraud_probability
fraud_prediction
```

CatBoost prediction endpoint:

```bash
curl -X POST http://localhost:8000/predict/catboost \
  -H "Content-Type: application/json" \
  -d "{\"data\":{\"TransactionDT\":86400,\"TransactionAmt\":100.0,\"card1\":1234,\"card2\":111,\"card3\":150,\"card4\":\"visa\",\"addr1\":100}}"
```

Expected CatBoost response fields:

```text
fraud_probability
fraud_prediction
threshold
model_version
model_family
feature_count
```

Metrics:

```bash
curl http://localhost:8000/metrics/
```

Useful metric names:

```text
api_requests_total
api_request_latency_seconds
```

## Notes

- `/predict` remains the v1 LightGBM endpoint.
- Use `/predict/catboost` for CatBoost. The `/predict/v2` alias remains available until client migration is verified.
- This Compose foundation does not change prediction logic.
- This Compose foundation does not modify model artifacts.
- Airflow is a v1.0.0 work package with fresh PostgreSQL metadata storage and runtime-injected credentials.

