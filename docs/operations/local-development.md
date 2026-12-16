# Local development with Docker Compose

For v1.0.0 scope and acceptance criteria, see the [MVP release plan](../planning/mvp-plan.md). The setup below describes the existing implementation.

## Purpose

This document describes the existing local Docker Compose foundation for Vora Fraud Detection System.

The local stack includes:

- FastAPI service serving `api.main:app`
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

### Model-free checks

Run the same checks as CI from the repository root with the locked environment.

```bash
uv run --locked python -c 'from kafka import KafkaAdminClient, KafkaConsumer, KafkaProducer'
uv run --locked ruff check tests/test_api_contract.py
uv run --locked ruff format --check tests/test_api_contract.py
uv run --locked mypy --explicit-package-bases --follow-imports=silent api/main.py tests/test_api_contract.py
uv run --locked pytest tests/test_api_contract.py tests/test_grafana_dashboard.py
```

The Kafka import check needs no broker. The API tests substitute predictor stubs
before loading the application. The Owner runs the full pytest suite and checks
that use project models or data.

### Build both images

Run these builds from the repository root in an approved Docker environment.
The images use Python 3.12 and install runtime dependencies from `uv.lock`.

```bash
docker build -t vora-api:py312 -f api/Dockerfile .
docker build -t vora-streaming:py312 -f api/streaming/Dockerfile .
```

## Services

| Service | Purpose | Local port |
| --- | --- | --- |
| `api` | FastAPI fraud prediction API | `8000` |
| `kafka` | Local single-node Kafka broker | `9092`, `29092` |
| `kafka-ui` | Browser UI for local Kafka inspection | `8080` |

## Artifact Availability

The root `model_artifacts/` directory is mounted into the API container as read-only:

```text
./model_artifacts:/app/model_artifacts:ro
```

This keeps v1 artifacts and locally extracted v2 release artifacts available to the API container without copying generated model artifacts into the Docker image or committing generated Model v2 artifacts to Git.

The root `artifacts/` directory is also mounted so file-based API metrics can be written locally:

```text
./artifacts:/app/artifacts
```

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

Model v2 prediction endpoint:

```bash
curl -X POST http://localhost:8000/predict/v2 \
  -H "Content-Type: application/json" \
  -d "{\"data\":{\"TransactionDT\":86400,\"TransactionAmt\":100.0,\"card1\":1234,\"card2\":111,\"card3\":150,\"card4\":\"visa\",\"addr1\":100}}"
```

Expected v2 response fields:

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
- `/predict/v2` remains the v2 CatBoost endpoint.
- This Compose foundation does not change prediction logic.
- This Compose foundation does not modify model artifacts.
- Airflow is a v1.0.0 work package with fresh PostgreSQL metadata storage and runtime-injected credentials.

