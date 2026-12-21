# Local development with Docker Compose

For v1.0.0 scope and acceptance criteria, see the [MVP release plan](../planning/mvp-plan.md). The setup below describes the existing implementation.

## Purpose

This document describes the existing local Docker Compose foundation for Vora Fraud Detection System.

The `v0.5.0` rollback baseline uses a single CatBoost bundle and the
`POST /predict/catboost` scoring route. Kafka and Airflow
integration belong to the [v1.0.0 delivery plan](../planning/mvp-plan.md#delivery-sequence).

The default local stack runs the FastAPI service at `vora_fds.serving.main:app`.
Enable the optional `integration` profile to start the local Kafka broker and UI.

See the [v1.0.0 event processing and orchestration plan](../planning/event-processing-and-orchestration.md) for the future Kafka and Airflow integration.

## Local Python environment

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/) in
WSL and run the commands from the repository root with the committed `uv.lock`.

For a clean rebuild, deactivate the old environment and move it into the
repository's ignored `tmp/` directory before creating the new one. If `.venv`
is already set up, start at `uv sync`.

```bash
uv venv --python 3.12 --prompt vora-fds .venv
uv sync --locked --python 3.12
source .venv/bin/activate
python --version
uv pip check --python .venv/bin/python
```

The Bash prompt displays `(vora-fds)` after activating an environment created with this command.
The default install includes pytest, Ruff, and mypy. Use
`uv sync --locked --python 3.12 --group parquet` to add PyArrow for the CI checks.
Use `uv sync --locked --python 3.12 --group offline` for authorized workflows
that also need XGBoost. The `offline` group includes `parquet`.

### Verify a clean package install

Run the non-editable install from a temporary copy of the package sources.
This keeps setuptools build output, package metadata, and the test environment
under the repository's ignored `tmp/` directory.

```bash
(
  set -euo pipefail
  git check-ignore -v -- tmp/example
  mkdir -p tmp
  fds_check_dir="$(mktemp -d "$PWD/tmp/issue-122-install.XXXXXX")"
  mkdir -p "$fds_check_dir/source" "$fds_check_dir/scratch"
  tar --exclude='__pycache__' --exclude='*.egg-info' -cf - \
    pyproject.toml uv.lock README.md LICENSE src/vora_fds src/fraud_detection src/ml \
    | tar -xf - -C "$fds_check_dir/source"

  export UV_PROJECT_ENVIRONMENT="$fds_check_dir/.venv"
  export UV_CACHE_DIR="$fds_check_dir/uv-cache"
  export TMPDIR="$fds_check_dir/scratch"

  cd "$fds_check_dir/source"
  uv sync --locked --python 3.12 --no-editable --no-python-downloads
  uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"

  cd "$fds_check_dir"
  "$UV_PROJECT_ENVIRONMENT/bin/python" -I -B - <<'PY'
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
import sys

from fraud_detection.features.catboost_features import (
    CatBoostFeatureTransformer as PreviousCatBoost,
)
from fraud_detection.features.lightgbm_features import (
    FraudFeatureEngineeringEngine as PreviousLightGBM,
)
from vora_fds.features.catboost_features import CatBoostFeatureTransformer
from vora_fds.features.lightgbm_features import FraudFeatureEngineeringEngine
from ml.training.feature_engineering import FraudFeatureEngineeringEngine as LegacyLightGBM

assert sys.version_info[:2] == (3, 12)
assert distribution("vora-fraud-detection-system").metadata["Name"] == "vora-fraud-detection-system"
for name in (
    "vora_fds.serving.main",
    "vora_fds.serving.streaming.consumer",
    "vora_fds.bundles.create_catboost_bundle",
    "vora_fds.data.publish_transaction_snapshot",
    "vora_fds.data.process_test_batch",
    "vora_fds.data.transform_test_batch",
    "vora_fds.data.run_batch_prediction",
):
    spec = find_spec(name)
    assert spec and spec.origin and "site-packages" in Path(spec.origin).parts, name

assert LegacyLightGBM is PreviousLightGBM is FraudFeatureEngineeringEngine
assert PreviousCatBoost is CatBoostFeatureTransformer
print("Python 3.12, installed entry points, and legacy transformer imports verified")
PY
)
```

### Model-free checks

From the repository root, use the existing locked environment. The CI test
selection requires the `parquet` group for the snapshot publisher tests.

```bash
uv run --no-sync pytest tests/unit
uv run --no-sync python -I -B scripts/run_ci_tests.py
```

CI also runs these checks against the same installed dependencies. The Kafka
import check needs no broker.

```bash
uv run --no-sync python -c 'from kafka import KafkaAdminClient, KafkaConsumer, KafkaProducer'
uv run --no-sync ruff check .
uv run --no-sync ruff format --check src tests
uv run --no-sync mypy
```

Use `uv run --no-sync ruff format src tests` to apply formatting. The
`--check` form verifies formatting without rewriting files. Ruff excludes
historical notebooks. Mypy checks `src/`, `scripts/`, `tests/unit/`, and
`tests/integration/`. Both tools store their caches under ignored `tmp/`.

The CI runner validates the paths in [the test manifest](../../tests/ci-selection.txt)
before launching pytest. The manifest includes the data schema and stubbed
LightGBM candidate unit tests and the transaction snapshot integration tests.
Select other integration modules individually after checking their requirements,
including optional Torch for the neural-network construction test.

Each CI run uses a unique fixture directory under
ignored `tmp/ci/`. The runner retains directories from successful, failed, and
interrupted runs. Remove an individual run directory manually when its output
is no longer needed. GitHub Actions manages its runner workspace. Bare pytest
selects only `tests/unit/` and uses pytest's usual temporary storage.

To check just the snapshot publisher in the same environment:

```bash
uv run --no-sync pytest tests/integration/test_publish_transaction_snapshot.py
```

### Owner-run tests

From the repository root, verify the required dependencies, permitted data,
and approved bundle inputs before running model integration checks. This
directory includes tests that fit models or preprocessors. The data-flow smoke
test fits a CatBoost feature transformer using synthetic inputs. The LightGBM
API smoke test uses one synthetic transaction and the real LightGBM bundle from
the configured `FDS_MODEL_ROOT` or the legacy `model_artifacts/` directory.

```bash
uv run --no-sync pytest tests/model_integration
```

Run the full suite explicitly with the approved inputs and dependencies for
all selected tests. This includes model integration and evaluation scenarios.

```bash
uv run --no-sync pytest tests
```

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
writing outputs. CatBoost checks its bundle on the first scoring request.
`/health` reports that the API is running, and `POST /predict/catboost`
returns HTTP 503 if required bundle files are missing. A configured root
selects the canonical bundle layout for both models.

With the variable unset, LightGBM reads `model_artifacts/` and CatBoost reads
`artifacts/models/catboost/`.

### Prepare a fresh CatBoost rollback candidate

The fresh GPU run is recorded in the
[v0.5.0 rollback evidence](../evidence/legacy-rollback-baseline.md#fresh-v050-candidate).
For a separately approved training run, use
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
uv run --no-sync python -B -m vora_fds.data.create_catboost_splits
```

It reads both inputs from `lakehouse/raw/`, joins the transaction and identity
files, applies the chronological
70/15/15 split, and writes `train.parquet`, `validation.parquet`, and
`split_record.json` to `lakehouse/splits/catboost/`. Rows that share a cutoff
timestamp all move to the later split, so the boundaries can differ slightly
from the `v0.4.0` split. The command uses transaction timestamps to determine
the cutoff and excludes Test rows from its outputs. The Parquet predicate does
not guarantee that a batch crossing the cutoff is never decoded. The command
records the Test row count and first timestamp and reads the whole identity
file for the join. Review the split record before
approving the training run.

The training command reads the Train and Validation paths and SHA-256 values
from `lakehouse/splits/catboost/split_record.json` and checks each digest before
decoding the corresponding file. Use an editable
checkout from the Git repository root, with the `offline` dependency group
installed for the Parquet inputs below. Training defaults to GPU, matching
the historical training device. Use `--device CPU` for an approved CPU run
and record the change. The app uses CPU for inference.

```bash
uv run --no-sync python -B -m vora_fds.bundles.create_catboost_bundle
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
`python -m vora_fds.bundles.validate_catboost_bundle --artifact-dir "$BUNDLE_DIR"`,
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

### Back up and verify the candidate

Run from the repository root. The command copies all seven files to a
new directory under the ignored `artifacts/models/rollback/` path and checks
the source and backup against the
[Owner-recorded candidate checksums](../evidence/legacy-rollback-baseline.md#candidate-bundle-checksums),
including the checksum of `manifest.json`. If a backup already exists, the
command verifies that copy in place. This local copy shares the
checkout's storage and does not provide independent recovery if that storage
is lost.

```bash
.venv/bin/python -B -m vora_fds.bundles.backup_catboost_bundle
```

### Restore and verify CPU inference

From the repository root, stop the running rehearsal and preserve the
original bundle in a sibling directory ending in `.original`. The commands
check both bundle paths before stopping the app or moving files, and stop
if the sibling destination already exists. They restore the backup to the
original bundle path and check all seven restored files against the tracked
checksums. The split files are needed only for reproducing training.

```bash
model=catboost-v0.5.0-20261220T090609Z-f1302bc5
bundle="artifacts/models/$model"
backup="artifacts/models/rollback/$model"

test -n "${model:-}" && test -f "$bundle/manifest.json" && test -f "$backup/manifest.json" &&
test ! -e "$bundle.original" && test ! -L "$bundle.original" &&
docker compose -f compose.v050.yaml down &&
mv -T -- "$bundle" "$bundle.original" &&
mkdir -m 700 -- "$bundle" &&
cp -a -- "$backup/." "$bundle/" &&
(cd "$bundle" && sha256sum --strict -c ../../../docs/evidence/v0.5.0-catboost.sha256) &&
.venv/bin/python -B -m vora_fds.bundles.validate_catboost_bundle --artifact-dir "$bundle" &&
FDS_V050_MODEL_VERSION="$model" docker compose -f compose.v050.yaml up --build --force-recreate --wait
```

Run these steps only after Owner approval for the model-bearing check and
local image build. A failed checksum or validation check stops the command
before it starts the app. The explicit model version pins the mount and the
expected response. Compose starts a fresh container and mounts the restored
bundle read-only in CatBoost-only mode. Its synthetic prediction healthcheck verifies the model ID, 831
features, threshold `0.10`, and a valid fraud probability. Record the checked
source revision, image identity, bundle manifest checksum, and observed
response. For the full rehearsal, also verify that `GET /health` and
`GET /metrics/` return `200` and the other scoring routes return `404`.
Record score parity separately if a reference score and tolerance are
approved. The rehearsal performs CPU inference without opening the held-out
Test partition.

## Start the local API with reload

From the repository root, install the new launcher if the environment was
synced before this change. The inexact sync retains installed optional
packages such as XGBoost.

```bash
uv sync --locked --inexact --group parquet
```

Then start the API:

```bash
uv run --no-sync vora-fds-dev
```

The launcher binds to `127.0.0.1:8000`, watches `src/` for changes, and defaults
to CatBoost-only mode. An explicit `FDS_SCORING_MODE` takes precedence. The API
accepts `dual` or `catboost-only`. In CatBoost-only mode, `/health` and `/docs`
are available without a bundle, and the LightGBM `POST /predict` route is
disabled.

For CatBoost scoring, use the default `artifacts/models/catboost/` bundle
directory or set `FDS_MODEL_ROOT` to the parent of a `catboost/` bundle
directory. The Owner verifies scoring with an approved trained bundle.

## Start the API with Docker Compose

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

