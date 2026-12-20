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

### Prepare a fresh CatBoost rollback candidate

Retraining remains on hold. After separate Owner approval for a run, use
two approved files under `lakehouse/splits/` containing raw transaction fields,
identity attributes joined within the approved data preparation, and the
binary `isFraud` label. Retain `TransactionID` and `TransactionDT`.
Both files must contain the 432 historical raw input columns in their original
order, as listed in `CATBOOST_RAW_INPUT_COLUMNS`. The trainer rejects missing,
unexpected, or reordered columns and unsupported or unexpected column types.
Numeric card, address, and identity fields must be stored as numbers.
Use the same column types in both files. The `v0.4.0` reference split was
chronological 70/15/15 Train, Validation, and Test. Record any deviation in
boundaries or population in the approved split record. The splits must have disjoint
transaction IDs, with all Train timestamps strictly preceding Validation.
The trainer checks the Train/Validation boundary only. Keep Test in its
protected location.

Create both files from `lakehouse/raw/` with the split command, which also
requires a clean source checkout and the `offline` dependency group:

```bash
uv run --no-sync python -B -m fraud_detection.data.create_catboost_splits
```

It reads both inputs from `lakehouse/raw/`, joins the transaction and identity
files, applies the chronological
70/15/15 split, and writes `train.parquet`, `validation.parquet`, and
`split_record.json` to `lakehouse/splits/catboost/`. Rows that share a cutoff
timestamp all move to the later split, so the boundaries can differ slightly
from the `v0.4.0` split. The command reads only timestamps from the Test
period's transaction rows and records the Test row count and first timestamp.
It reads the whole identity file for the join. Review the record, then set
`TRAIN_SHA256` and `VALIDATION_SHA256` from it.

The training command checks each digest before decoding that file. Use an editable
checkout from the Git repository root, with the `offline` dependency group
installed for the Parquet inputs below. The example selects CPU,
which is a change from the historical GPU run. Record the device for the
actual approved run:

```bash
uv run --no-sync python -B -m fraud_detection.bundles.create_catboost_bundle \
  --train-path lakehouse/splits/catboost/train.parquet \
  --train-sha256 "$TRAIN_SHA256" \
  --validation-path lakehouse/splits/catboost/validation.parquet \
  --validation-sha256 "$VALIDATION_SHA256" \
  --device CPU
```

This command requires a clean source checkout. It fits preprocessing on
Train, uses Validation for CatBoost's best iteration and reported metrics,
and keeps the threshold at `0.10`. The trainer checks the 831-feature count
and the order shared by its transformer, model, and feature file. Compare the
ordered feature names with the approved historical rollback list separately.
Fresh transformers match whole-number card, address, and identity values to the
Train spelling, so an API value of `111` matches `111.0`. Previously serialized
transformers keep exact matching. The selected
device must work for the run to complete. The command writes the six canonical
bundle files, including
`model.joblib` and `feature_transformer.joblib`, plus `manifest.json`. The
manifest records the source commit, input SHA-256s, chronological boundaries,
dependency versions, model ID, and output SHA-256s. The command stages the files
under `artifacts/models/` and publishes them as
`catboost-v0.5.0-<run-id>/` after the manifest is complete. Use the
`manifest_path` from the command output to locate the bundle.

The evaluation report records Test as pending. The Owner can verify the
candidate's internal consistency, checksums, load compatibility, and serialized
feature order with
`python -m fraud_detection.bundles.validate_catboost_bundle --artifact-dir "$BUNDLE_DIR"`,
where `BUNDLE_DIR` is the directory containing that manifest.
Separately compare the manifest's source revision and input SHA-256s with the
approved run record.
Candidate validation and rollback scoring do not complete Test evaluation
or grant release acceptance. Record any separately approved Test evaluation as
separate evidence tied to the candidate and its manifest checksums. Historical
archives remain supported by the archive validator.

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

After the Owner approves the local build and model-bearing check, verify the
fresh candidate with the directory validator. Record the source revision and
verify that it matches the revision in `manifest.json`. Mount the verified
candidate directory read-only. Set `BUNDLE_DIR` to the absolute path of the
validated `artifacts/models/catboost-v0.5.0-<run-id>/` directory. From the
repository root:

```bash
docker build -t vora-fds-rollback:local -f deploy/docker/api.Dockerfile .
docker run --rm --publish 127.0.0.1:8000:8000 \
  --env FDS_SCORING_MODE=catboost-only \
  --env FDS_MODEL_ROOT=/app/artifacts/models \
  --mount "type=bind,source=$BUNDLE_DIR,target=/app/artifacts/models/catboost,readonly" \
  vora-fds-rollback:local
```

With the container running, check `GET /health`, then send the synthetic
sample in the [CatBoost prediction contract](../interfaces/prediction-api.md#post-predictcatboost)
to `POST /predict/catboost`. Confirm the response identifies CatBoost with
831 features, a `0.10` threshold, and the model version recorded in the
verified candidate metadata. Verify that the other scoring routes return
`404` and that `GET /metrics/` remains available. Record the source revision,
image identity, candidate manifest and checksums, mode, and observed score. No reference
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

