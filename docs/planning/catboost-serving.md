# Historical CatBoost API Integration Proposal

Historical planning record for the CatBoost candidate before the v0.5.0 layout change. For the maintained routes and bundle layout, see the [prediction API](../interfaces/prediction-api.md) and [local development guide](../operations/local-development.md#artifact-availability).

## 1. Serving Baseline at the Time of the Proposal

When this proposal was written, the API served the legacy LightGBM bundle through `POST /predict`.

The proposal recorded the following baseline:

- `/predict` continued to use the production LightGBM bundle.
- The proposal referred to the CatBoost bundle as a release asset outside the source tree.
- Normal API serving and CI did not require PyTorch.

The earlier work covered bundle creation, release packaging, and reproducibility. The maintained API contract describes the CatBoost integration that followed.

## 2. Compatibility Requirements for the LightGBM Endpoint

`/predict` must remain the stable LightGBM production endpoint until a separately reviewed implementation branch changes that policy.

Protection rule:

- Preserve `/predict` behavior while planning the CatBoost endpoint.
- Keep CatBoost bundle loading outside the LightGBM `/predict` code path.
- Do not replace, overwrite, rename, or reinterpret legacy LightGBM artifacts.
- Keep existing legacy LightGBM API request and response behavior stable for current clients.

The proposal required regression tests for the LightGBM endpoint.

## 3. Proposed CatBoost Endpoint

The proposal recommended a separate CatBoost endpoint:

```text
POST /predict/v2
```

This keeps legacy LightGBM behavior isolated while allowing the CatBoost candidate to be validated with explicit clients, controlled traffic, and separate monitoring. It is safer than changing `/predict` in place because existing consumers keep receiving the same LightGBM contract.

## 4. Proposed Endpoint Design

Initial endpoint plan:

- Keep `POST /predict` on LightGBM.
- Add `POST /predict/v2` in a future implementation branch.
- Treat `POST /predict/v2` as an explicit CatBoost endpoint.
- Consider optional future model-version selection only after review.

Optional model-version selection could look like a request field or query parameter in a later design, but it should not be introduced until the team reviews operational risks, client compatibility, monitoring labels, rollback behavior, and default-version semantics.

## 5. Artifact Loading Plan

CatBoost candidate runtime artifacts should come from the GitHub Release asset:

- Release tag: `v0.3.0`
- Asset: `model_v2_catboost_artifacts.zip`

The release asset should be downloaded and extracted into a local or server artifact directory outside Git-tracked source files. The serving process should load only the extracted CatBoost files from the configured CatBoost artifact directory.

Expected extracted files:

```text
feature_columns_v2.json
feature_transformer_v2.joblib
fraud_catboost_v2.joblib
metadata_v2.json
model_v2_evaluation_report.json
threshold_v2.json
```

Before serving traffic, the artifact directory should pass the CatBoost candidate reproducibility validation flow, including required file checks, feature count checks, threshold checks, metadata checks, evaluation report checks, and joblib load checks.

The future API implementation branch should fail startup or disable `POST /predict/v2` if required CatBoost artifacts are missing or fail reproducibility validation.

## 6. Feature Transformation Plan

The proposed CatBoost endpoint used the serialized fitted transformer:

```text
feature_transformer_v2.joblib
```

Prediction-time feature handling should:

- Apply the fitted `FeatureEngineeringV2` transformer loaded from the CatBoost artifact directory.
- Load `feature_columns_v2.json` as the ordered runtime feature contract.
- Reindex or align transformed features to the exact `feature_columns_v2.json` order.
- Validate that the final prediction matrix has exactly 831 features before prediction.
- Fail closed with a clear validation error if required transformed features are missing, feature count is not 831, or feature order cannot be enforced.

The future implementation branch must not change `FeatureEngineeringV2` behavior as part of endpoint wiring.

## 7. Threshold Policy

The CatBoost candidate should use the threshold stored in:

```text
threshold_v2.json
```

Current approved threshold:

```text
0.10
```

The endpoint should use this threshold to convert `fraud_probability` into `fraud_prediction`. The threshold should also be included in the response so clients and monitoring can verify which operating policy was applied.

## 8. Response Contract Plan

The planned `POST /predict/v2` response should include:

```json
{
  "fraud_probability": 0.1641,
  "fraud_prediction": 1,
  "threshold": 0.1,
  "model_version": "v2",
  "model_family": "catboost",
  "feature_count": 831
}
```

Response fields:

- `fraud_probability`: model probability score for fraud.
- `fraud_prediction`: binary decision produced by applying the loaded threshold.
- `threshold`: threshold used for the decision, expected to be `0.10`.
- `model_version`: expected to be `v2`.
- `model_family`: expected to be `catboost`.
- `feature_count`: expected to be `831`.

The existing `/predict` response contract should remain unchanged for the legacy LightGBM bundle.

## 9. Testing Plan

Future implementation work should include:

- regression tests for the LightGBM `/predict` endpoint.
- CatBoost artifact loading tests using temporary fake artifacts for normal CI.
- CatBoost schema tests for request validation, response shape, and metadata fields.
- CatBoost endpoint tests for probability output, threshold application, feature count validation, missing feature behavior, and artifact-load failure behavior.
- Separate tests or guarded checks for real release artifacts outside normal lightweight CI.

Normal CI should not require the real 66 MB release asset and should not require PyTorch.

## 10. Monitoring Plan

CatBoost candidate serving should emit or expose monitoring signals for:

- Alert rate: share of predictions where `fraud_prediction` is `1`.
- Prediction latency: endpoint and model inference latency for `/predict/v2`.
- Model version usage: request counts by `model_version` and `model_family`.
- Error rate: failed requests, artifact loading failures, transformation failures, and prediction failures.
- Feature validation failures: missing transformed features, wrong feature count, and schema alignment errors.

Monitoring labels should clearly separate LightGBM traffic on `/predict` from CatBoost traffic on the proposed route.

## 11. Rollback Plan

Rollback should be simple because `/predict` remains on the legacy LightGBM bundle.

Rollback options:

- Keep `/predict` serving the legacy LightGBM bundle throughout initial CatBoost candidate rollout.
- Disable `/predict/v2` if CatBoost candidate errors, latency, alert rate, or data quality signals exceed agreed limits.
- Switch the configured release tag or extracted artifact directory to roll back the CatBoost bundle.
- Restore a previously validated CatBoost candidate release asset if a newer CatBoost artifact package fails validation.

Rollback should not require modifying legacy LightGBM artifacts or changing the LightGBM `/predict` path.

## 12. Explicit Non-Goals

This branch is documentation-only.

Non-goals:

- No `/predict` modification.
- No CatBoost candidate runtime integration.
- Runtime loading of the CatBoost bundle was outside the proposal's scope.
- No generated artifact commit.
- No legacy LightGBM artifact modification.
- No runtime API behavior change.
- No `FeatureEngineeringV2` behavior change.
- No PyTorch requirement for normal CI or API serving.
