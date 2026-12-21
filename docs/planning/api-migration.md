# API migration plan

API (application programming interface) contracts cover transaction submission, result retrieval and analyst review.

Target product release: `v1.0.0`. Status: proposed. Parent tracker: [#88](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/88). The first product implementation is the backend scoring and capacity-aware review API. Frontend implementation follows the verified API contract. The [Kafka and Airflow integration plan](event-processing-and-orchestration.md) defines event delivery and close-window processing for that contract.

## Before writing API code

1. Review and carry forward the existing local documentation changes. Confirm the accepted structure and the next issue-scoped batch using the [repository layout and migration map](../architecture/repository-layout.md). Verify path and import parity against the baseline before feature coding.
2. Record the clean baseline, current endpoints, startup and artifact behavior, model metadata, and supported dependency environment. The [legacy API snapshot](../evidence/legacy-prediction-api.md) records the current routes separately from this plan. Capture observed behavior in actual tests later with approved inputs.
3. Use the [review-capacity integration plan](review-capacity.md) to choose the model and review policy. Agree on API versioning, threshold, review window and budget, frontend response contract, and release limits. When this work package is ready and approved, open one API implementation child of #88, create its issue branch from `dev`, and record the scoped work there.

## Proposed v1.0.0 API

| Boundary | Proposal |
| --- | --- |
| Submit a transaction | `POST /api/v1/predictions` validates and enqueues a transaction. Return `202 Accepted`, its `transaction_id`, and a result link after the configured Kafka acknowledgement. Use `/api/v1` as the major HTTP (Hypertext Transfer Protocol) contract for the `v1.0.0` product release. |
| Retrieve the result | `GET /api/v1/predictions/{transaction_id}` serves the persisted score and model version or the recorded terminal failure. The submission response represents pending processing while the worker has yet to publish a visible result. |
| Review queue | Propose `GET /api/v1/review-queue` for an approved closed window. Return ranked items, window and policy identifiers, budget, and selected and deferred counts. Keep the queue result separate from a single-transaction scoring response. |
| Release and document metadata | Product release `v1.0.0`. Use OpenAPI `info.version: 1.0.0` for the first approved API contract document. |
| Existing routes | The `v0.5.0` rollback configuration explicitly selects CatBoost-only mode, and the local reload launcher uses it by default. Both serve `POST /predict/catboost`. Regular Docker Compose and direct startup of the API image default to dual mode, which also serves LightGBM through `POST /predict`. At the approved product cutover, retire the legacy scoring routes and serve `POST /api/v1/predictions` with the newly accepted model. Before cutover, verify consumer migration and the rollback procedure. |
| Model identity | Return the selected model's actual identity and version independently from the application release. Keep existing model bundle paths, persisted transformer imports, thresholds, and metric labels compatible during discovery and migration. |
| Behavior | Validate the supported transaction feature schema. Define score semantics, request correlation, response and error shapes, access appropriate to intended exposure, and readiness behavior when the model is unavailable. |

Use FastAPI routers to separate prediction and health routes when implementing the API. Keep the ASGI entry point stable during the move. The URL path convention is a Vora Fraud Detection System design choice. OpenAPI provides a separate document version field. [FastAPI router guidance](https://fastapi.tiangolo.com/tutorial/bigger-applications/#apirouter) · [OpenAPI Info Object](https://spec.openapis.org/oas/v3.1.0.html#info-object)

Specify the pending lookup response, authorization, and polling interval in OpenAPI before implementation. The frontend must handle the interval between broker acknowledgement and the first visible PostgreSQL result, then stop polling on success or terminal failure. [HTTP 202 Accepted](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.3)

## Submission idempotency

Require an `Idempotency-Key` HTTP header on `POST /api/v1/predictions`. For v1.0.0 the client uses its stable `transaction_id` as the key value and sends the same key and canonical input on every retry. Scope the key to the authenticated or otherwise authorized source. Reserve the key and normalized input fingerprint atomically in PostgreSQL before publishing and retain the reservation for the supported retry window. [Idempotency-Key header design draft](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/09/)

- A matching retry reuses the same transaction and result link. Return `202 Accepted` only after Kafka acknowledgement is confirmed. If publication is uncertain, the retry can republish using the same key. A repeated broker delivery is safe under the [worker contract](event-processing-and-orchestration.md#kafka-scoring).
- A repeated key with a different canonical input is rejected without changing the reservation or publishing the conflicting payload. Record header validation, conflict and retry response codes in OpenAPI before implementation.

## Proposed child issue under #88

**Title** — Implement and verify the v1.0.0 prediction API

**Scope** — Add the approved canonical scoring contract to the existing FastAPI backend after the structure and packaging baseline is accepted. Verify the existing routes against the foundation baseline. Integrate the newly accepted model and migrate clients to the canonical route before retiring legacy scoring routes at approved cutover. Publish an OpenAPI contract suitable for frontend integration.

**Acceptance criteria**

- [ ] The selected scoring and queue routes, model identity, threshold, review window, budget and policy revision, input and output schemas, success and error examples, and version metadata are recorded in the API contract.
- [ ] Verify broker acknowledgement before acceptance, retry with the same key before and after acknowledgement, rejection of a reused key with changed input, result access, pending polling, and terminal failure reporting.
- [ ] Unit checks use stubs or synthetic inputs. Model-artifact integration checks run separately through the applicable Owner-approved execution path.
- [ ] Legacy route, artifact resolution, readiness and unavailable-model behavior are verified for the affected candidate, with evidence and limits recorded.
- [ ] Claude Code review findings are checked and recorded. The Owner accepts the PR into `dev` after applicable tests and reviews pass.

Treat future work packages the same way. Confirm scope, use an explicitly approved child issue and issue branch, implement only that work package, obtain Claude Code review at the applicable checkpoint, and integrate into `dev` through Owner-approved PRs. Keep the stable release step separate.
