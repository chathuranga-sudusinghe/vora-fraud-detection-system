# Vora Fraud Detection System API

The setup below describes the existing implementation. See the [legacy API snapshot](../evidence/legacy-prediction-api.md) for the historical record and the [API migration plan](../planning/api-migration.md) for the proposed v1.0.0 contract.

## Overview

The Vora Fraud Detection System API provides a FastAPI REST interface for fraud prediction.

The default API configuration serves:

- LightGBM predictions through `POST /predict`
- CatBoost predictions through `POST /predict/catboost`
- Prometheus-compatible metrics through `GET /metrics/`

For the `v0.5.0` rollback, set `FDS_SCORING_MODE=catboost-only`. In this
mode, `POST /predict/catboost` is the only scoring route and the API starts
without loading LightGBM artifacts. Health and metrics remain available.

## Base URL

```text
http://localhost:8000
```

## Endpoints

### GET /

Root health-style message for the API service.

Response:

```json
{
  "message": "Fraud API is running"
}
```

### GET /health

Health check endpoint.

Response:

```json
{
  "status": "healthy"
}
```

### POST /predict

LightGBM fraud prediction endpoint.

Model family: LightGBM

Request body:

```json
{
  "data": {
    "TransactionDT": 86400,
    "TransactionAmt": 100.0,
    "card1": 1234,
    "card2": 111,
    "card3": 150,
    "card4": "visa",
    "addr1": 315
  }
}
```

Response fields:

- `fraud_probability`
- `fraud_prediction`

Example response:

```json
{
  "fraud_probability": 0.1641,
  "fraud_prediction": 1
}
```

Error response:

```json
{
  "detail": "Prediction error"
}
```

### POST /predict/catboost

CatBoost fraud prediction endpoint for both the default and `v0.5.0` rollback configurations.

Model family: CatBoost

Request body:

```json
{
  "data": {
    "TransactionDT": 86400,
    "TransactionAmt": 100.0,
    "card1": 1234,
    "card2": 111,
    "card3": 150,
    "card4": "visa",
    "addr1": 315
  }
}
```

Response fields:

- `fraud_probability`
- `fraud_prediction`
- `threshold`
- `model_version`
- `model_family`
- `feature_count`

Example response:

```json
{
  "fraud_probability": 0.039,
  "fraud_prediction": 0,
  "threshold": 0.1,
  "model_version": "catboost-20261216T140000Z-0123abcd",
  "model_family": "catboost",
  "feature_count": 831
}
```

If a required CatBoost bundle file is missing, the endpoint returns HTTP 503:

```json
{
  "detail": "CatBoost model bundle is not available"
}
```

Other CatBoost prediction errors return HTTP 500:

```json
{
  "detail": "CatBoost prediction error"
}
```

### GET /metrics/

Prometheus-compatible metrics endpoint.

Useful API metrics include:

- `api_requests_total`
- `api_request_latency_seconds`

Metric labels include:

- `endpoint`
- `model_version`
- `model_family`
- `status`

Note: `GET /metrics` may redirect to `GET /metrics/`.

## Logging

File-based API metric logging is implemented in:

```text
src/vora_fds/serving/telemetry/metrics_file_logger.py
```

Prediction metric events are written to:

```text
artifacts/metrics/api_metrics.jsonl
```

Logged events include request metadata such as endpoint, model version, model family, status, fraud probability, and prediction result when available.
