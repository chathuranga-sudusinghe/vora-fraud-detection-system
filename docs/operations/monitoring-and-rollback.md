# Monitoring and rollback

## Current serving baseline

The FastAPI application exposes LightGBM and CatBoost scoring routes. The [prediction contract](../interfaces/prediction-api.md) documents request and response fields, and the [API migration plan](../planning/api-migration.md) defines the planned `v1.0.0` cutover.

| Route | Model | Artifact loading |
| --- | --- | --- |
| `POST /predict` | LightGBM (`v1`) | The predictor loads its bundle during application initialization. |
| `POST /predict/catboost` | CatBoost | The predictor loads and validates its bundle on demand. A missing bundle can surface on the first scoring request. |

Before retiring the `/predict/v2` alias, verify that known clients use `/predict/catboost` and check `api_requests_total` for traffic still using the alias during the agreed observation window. Metrics record the requested endpoint separately for each route.

The `GET /health` route reports application health. Verify the CatBoost route separately when assessing model readiness because its bundle is loaded on demand. The CatBoost handler returns a scoring error on artifact or prediction failure and has no automatic fallback to LightGBM.

## Observability

FastAPI exposes Prometheus metrics at `/metrics/`. A request to `/metrics` may redirect to the trailing-slash path. The scoring handlers emit `api_requests_total` and `api_request_latency_seconds` with `endpoint`, `model_version`, `model_family`, and `status` labels. The current handler labels are `success` and `error`. Handler metrics do not cover requests that fail framework-level validation before entering the handler.

Use the [Prometheus configuration](../../monitoring/prometheus/prometheus.yml) and the [Grafana dashboard definition](../../monitoring/grafana/dashboards/fraud-inference.json) to inspect request volume, errors, and request latency percentiles by route. The histogram measures elapsed time inside the handler. Measure feature transformation and inference separately before attributing a latency regression to either stage. Historical validation is recorded in the [monitoring smoke tests](../evidence/monitoring-smoke-tests.md).

The application writes JSON Lines scoring records to `artifacts/metrics/api_metrics.jsonl`. Successful handler records include `fraud_probability` and `fraud_prediction`. Successful CatBoost records also include `threshold` and `feature_count`. Failed handler records report the error status. Derive alert rate as the share of successful predictions flagged as fraud. Verify access and retention before using those records in a shared environment.

## Operational checks

- Review error rate, p50/p95/p99 request latency, and alert rate separately for each route. Record the observation window, traffic volume, bundle identity, and applicable limits.
- Check artifact readiness, feature order, model version, and threshold whenever a bundle changes. The historical CatBoost candidate had 831 ordered features and a threshold of `0.10`. Treat its validation and test alert rates as historical comparison evidence. Agree on alert limits for the candidate and environment being assessed. [CatBoost readiness evidence](../evidence/catboost-readiness.md)
- Track finer categories such as artifact-load failures, feature-contract failures, and release tags if required for the operating environment. Verify instrumentation before depending on those categories. Keep transaction payloads out of monitoring records.

## Rollback

Document the recovery revision, known-good bundle, traffic control, and accountable operator before enabling a deployment. Investigate sustained scoring failures, invalid artifacts, violated feature contracts, excessive latency, and unexpected alert-rate shifts against the agreed operating limits.

1. Use the approved deployment or routing control to suspend traffic to the affected route. The current API registers both routes in code. Confirm the traffic-control mechanism for the target environment during release verification.
2. Restore the last validated compatible image and bundle, or keep the route isolated if a safe restore has not been verified. Preserve the LightGBM route during a CatBoost-only recovery where the validated environment supports it.
3. Recheck the affected route, the independent route, and the relevant metrics before restoring traffic. Record the trigger, affected revision and bundle, actions, and recovery evidence.

The Owner runs model-bearing smoke checks, any deployment, and any live rollback using approved inputs and safeguards. See the [AWS simulation design](../architecture/aws-fraud-simulation.md) for the proposed next release environment and recovery checks.
