# Local development with Docker Compose

For v1.0.0 scope and acceptance criteria, see the [MVP release plan](../planning/mvp-plan.md). The setup below describes the existing implementation.

## Purpose

This document describes the existing local Docker Compose foundation for Vora Fraud Detection System.

The `v0.5.0` rollback baseline uses a single CatBoost bundle and the
`POST /predict/catboost` scoring route. Kafka and Airflow
integration belong to the [v1.0.0 delivery plan](../planning/mvp-plan.md#delivery-sequence).

The default local stack runs the FastAPI service at `fraud_detection.serving.main:app`.
Enable the optional `integration` profile to start the local Kafka broker and UI.

See the [v1.0.0 event processing and orchestration plan](../planning/event-processing-and-orchestration.md) for the future Kafka and Airflow integration.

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
uv run --locked pytest tests/test_api_contract.py tests/test_grafana_dashboard.py tests/test_model_bundle_paths.py tests/test_predict_catboost.py
```

The Kafka import check needs no broker. The API and bundle-path tests use stubs
and purpose-built fixtures. The Owner runs the full pytest suite and checks that
use project models or data.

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
| `kafka` | Local single-node Kafka broker, `integration` profile | `9092`, `29092` |
| `kafka-ui` | Browser UI for local Kafka inspection, `integration` profile | `8080` |

## Artifact Availability

| Checkout path | Container path | Purpose |
| --- | --- | --- |
| `artifacts/models/` | `/app/artifacts/models` | Read-only serving location with `lightgbm/` and `catboost/` subdirectories |
| `model_artifacts/` | `/app/model_artifacts` | Temporary read-only compatibility mount until the v0.5.0 bundle cutover |
| `artifacts/metrics/` | `/app/artifacts/metrics` | Writable API metrics |

Set `FDS_MODEL_ROOT=artifacts/models` to use the canonical bundle layout for
the API, standalone LightGBM scorer, and batch jobs. Supply the bundle
subdirectory for each enabled model. Compose passes the variable to the API.
The Kafka consumer calls
the API over HTTP and does not load model files. Use the same approved bundle
root throughout a batch run.

With the variable set, LightGBM checks for the model, transformer, feature
columns, threshold, and metadata files
before loading a model or transformer. Batch jobs check before reading data or
writing outputs. CatBoost checks its bundle on the first scoring request, so
`/health` can still report that the API is running while CatBoost scoring
returns an error. A configured root disables legacy fallback for both models.

While the variable is unset, LightGBM still reads `model_artifacts/`. CatBoost
retains its existing selection rule, using `artifacts/models/catboost/` when
that directory exists and `model_artifacts/` otherwise. Verify compatibility
before retiring legacy mounts or bundles.

For an Owner-run reproduction, use `python -m fraud_detection.bundles.create_catboost_bundle --device GPU --confirm-test-evaluation --write-artifacts --output-dir <run-directory>/bundle`
after approving the held-out Test evaluation and the device. Use `--device CPU`
only for an explicitly selected CPU run. The command stops if the selected
device fails. Use a fresh run directory under `tmp/`.
The new bundle has purpose-based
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

The Owner-run LightGBM training command writes each candidate and its
`manifest.json` together under the ignored `tmp/lightgbm/<run-id>/` directory.
A run with no valid manifest is incomplete. The manifest records the source
Git commit and repository-relative paths and SHA-256 values for the four Train
and Validation feature and label files. Start from a clean checkout and keep
the source revision and inputs unchanged during the run. The command checks
the checkout before reading the splits and again before writing the manifest.
Supply `--split-cutoff-day` with the last Train day only when it is
known from a verified split record. The manifest otherwise records a null
cutoff. The API continues to use the existing LightGBM serving bundle until
a candidate and its compatibility checks are approved.

### LightGBM batch scoring

The batch scorer requires the curated Parquet columns, the bundle feature
list, and the model's feature names to match in order. A mismatch stops the
batch before it writes predictions or a success manifest. Keep the selected
bundle unchanged during scoring. The batch command records `model_version`
and `model_sha256` in the manifest alongside the model path. The version comes
from the configured bundle metadata or is `v1` for the legacy bundle. The
checksum is calculated from the same open model file used for scoring.

## Rehearse the CatBoost-only rollback

Set `FDS_SCORING_MODE=catboost-only` for the `v0.5.0` rollback. Compose
passes this setting through and defaults to `dual` for local development.
For a rehearsal without any LightGBM artifacts mounted, use a standalone
container and mount only the verified CatBoost bundle.

After the Owner approves the local build and model-bearing check, record the
source revision and verify the archive against the published release digest.
Run from the repository root:

```bash
git rev-parse HEAD
sha256sum --check <<'SHA256'
416d632ea257c939347428ba47fcdeab2df1f00fde3ede0e742471093f86e0b2  model_artifacts/model_v2_catboost_artifacts.zip
SHA256
```

After the checksum passes, stage the six files from that archive under
`tmp/catboost-rollback/bundle/`. Keep the archive filenames and omit
LightGBM files. From the repository root:

```bash
docker build -t vora-fds-rollback:local -f deploy/docker/api.Dockerfile .
docker run --rm --publish 127.0.0.1:8000:8000 \
  --env FDS_SCORING_MODE=catboost-only \
  --mount "type=bind,source=$PWD/tmp/catboost-rollback/bundle,target=/app/model_artifacts,readonly" \
  vora-fds-rollback:local
```

With the container running, check `GET /health`, then send the synthetic
sample in the [CatBoost prediction contract](../interfaces/prediction-api.md#post-predictcatboost)
to `POST /predict/catboost`. Confirm the response identifies CatBoost with
831 features, a `0.10` threshold, and the model version recorded in the
verified archive metadata. Verify that the other scoring routes return
`404` and that `GET /metrics/` remains available. Record the source revision,
image identity, archive checksum, mode, and observed score. No reference
score or numerical tolerance has been approved for this rehearsal. A
successful request establishes that the restored bundle can score. Report
score parity separately if a reference score and tolerance are approved.
The first scoring request checks CatBoost readiness because loading is lazy.

## Start the API

From the repository root:

```bash
docker compose up --build api
```

Run in the background:

```bash
docker compose up --build -d api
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

For separate Kafka integration development, start the optional services with
`docker compose --profile integration up -d kafka kafka-ui`.

## Local URLs

FastAPI:

```text
http://localhost:8000
```

Kafka UI when the `integration` profile is enabled:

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

LightGBM prediction endpoint in the default `dual` mode:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"data\":{\"TransactionDT\":86400,\"TransactionAmt\":100.0,\"card1\":1234,\"card2\":111,\"card3\":150,\"card4\":\"visa\",\"addr1\":100}}"
```

Expected LightGBM response fields:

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

- In `dual` mode, `/predict` serves LightGBM and the historical CatBoost
  alias remains available for compatibility.
- Use `/predict/catboost` for CatBoost. It is the only scoring route in
  `catboost-only` mode.
- This Compose foundation does not change prediction logic.
- This Compose foundation does not modify model artifacts.
- Airflow is a v1.0.0 work package with fresh PostgreSQL metadata storage and runtime-injected credentials.

