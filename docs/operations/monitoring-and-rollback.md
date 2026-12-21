# Monitoring and rollback

## Current serving baseline

The default FastAPI configuration exposes LightGBM and CatBoost scoring routes.
The `v0.5.0` rollback configuration uses `FDS_SCORING_MODE=catboost-only`
and exposes only `POST /predict/catboost` for scoring. The
[prediction contract](../interfaces/prediction-api.md) documents request and
response fields, and the [API migration plan](../planning/api-migration.md)
defines the planned `v1.0.0` cutover.

| Route | Model | Artifact loading |
| --- | --- | --- |
| `POST /predict` | LightGBM (`v1`) | The predictor loads its bundle during application initialization. |
| `POST /predict/catboost` | CatBoost | The predictor loads and validates its bundle on demand. A missing bundle can surface on the first scoring request. |

Before switching traffic to the CatBoost-only configuration, verify that
consumers use `/predict/catboost`. Keep the Kafka streaming consumer stopped
for the `v0.5.0` rollback rehearsal. Its default `API_URL` targets
`/predict`, which is unavailable in CatBoost-only mode. In the default
configuration, check `api_requests_total` for traffic on the other scoring
routes over the agreed observation window. Metrics record the requested
endpoint separately.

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

The [verified local rollback baseline](../evidence/legacy-rollback-baseline.md#owner-acceptance)
is `v0.5.0` in CatBoost-only mode. Its scoring check sends a synthetic
transaction to `POST /predict/catboost` with the approved CatBoost bundle.
Releases before `v0.5.0` are retained for historical reference only and are no
longer maintained. Their model bundles, including the LightGBM bundles from
`v0.3.0` and `v0.4.0`, are retired from scoring and rollback use.

During [#122 verification](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/122),
the legacy LightGBM `POST /predict` smoke test stopped at startup because its
bundle was unavailable. LightGBM scoring remains unverified for that run.
That smoke test is outside the CatBoost rollback acceptance for #122.
The legacy route remains available in dual mode until the
[planned API cutover](../planning/api-migration.md#proposed-v100-api).

Document the recovery revision, known-good bundle, traffic control, and accountable operator before enabling a deployment. Investigate sustained scoring failures, invalid artifacts, violated feature contracts, excessive latency, and unexpected alert-rate shifts against the agreed operating limits.

1. Use the approved deployment or routing control to suspend traffic to the affected route. Confirm the traffic-control mechanism for the target environment during release verification.
2. For the `v0.5.0` rollback, restore the validated compatible image and CatBoost bundle with `FDS_SCORING_MODE=catboost-only`, or keep the route isolated if a safe restore has not been verified.
3. Recheck `GET /health`, score a synthetic request at `POST /predict/catboost`, verify the other scoring routes return `404`, and check metrics before restoring traffic. Record the trigger, affected revision and bundle, actions, and recovery evidence.

The Owner runs model-bearing smoke checks, any deployment, and any live rollback using approved inputs and safeguards. See the [AWS simulation design](../architecture/aws-fraud-simulation.md) for the proposed next release environment and recovery checks.
