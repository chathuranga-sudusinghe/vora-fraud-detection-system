<h1 align="center">V O R A</h1>

<p align="center">
  <strong>Fraud Detection System</strong><br>
  Applied ML · Fraud Detection · Review Capacity
</p>

Vora Fraud Detection System (Vora FDS) is a transaction fraud-scoring project by Chathuranga Sudusinghe. The current baseline includes LightGBM and CatBoost inference through FastAPI, a local data lakehouse, batch scoring, and model-aware monitoring. The planned flagship release, `v1.0.0`, applies the author's [review-capacity research](https://github.com/chathuranga-sudusinghe/fraud-detection-review-capacity/tree/5d518fb47d556df78c362d33d2b9d120f44eb1fc) to prioritize transactions within a limited human review budget.

## Contents

- [Overview](#overview) and [implemented capabilities](#implemented-capabilities)
- [Architecture](#architecture) and [fraud scoring and review capacity](#fraud-scoring-and-review-capacity)
- [Security, data, and human oversight](#security-data-and-human-oversight)
- [AWS deployment and CI/CD](#aws-deployment-and-cicd)
- [Testing and evaluation](#testing-and-evaluation)
- [Technology stack and repository layout](#technology-stack-and-repository-layout)
- [Local setup](#local-setup)
- [Current limitations](#current-limitations), [roadmap](#roadmap), and [documentation](#documentation)
- [About Vora](#about-vora), [contributing](#contributing), and [license](#license)

## Overview

Vora FDS is maintained by [Chathuranga Sudusinghe](https://github.com/chathuranga-sudusinghe). It applies the author's [fraud review-capacity research](https://github.com/chathuranga-sudusinghe/fraud-detection-review-capacity/tree/5d518fb47d556df78c362d33d2b9d120f44eb1fc) to a scored transaction workflow with human review.

The `v0.5.0` target establishes a rollback baseline using the `v0.4.0` training methodology. The work covers the repository layout, model bundle creation and verification, and a scoring and recovery check for the selected bundles. See [#99](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/99) and the [rollback evidence](docs/evidence/legacy-rollback-baseline.md).

The planned `v1.0.0` workflow helps an analyst decide which transactions to review within a fixed capacity. FastAPI will accept transactions into Kafka, a worker will save results in PostgreSQL, and Airflow will rank eligible scored transactions when each window closes. The frontend will show the queue, model identity, budget, and selected and deferred counts.

| State | Evidence |
| --- | --- |
| Implemented | LightGBM and CatBoost prediction endpoints, feature engineering, training and evaluation code, local lakehouse transformations, and batch scoring. |
| Bounded validation | The [CatBoost readiness report](docs/evidence/catboost-readiness.md) records controlled serving, artifact, and monitoring checks for the assessed candidate. |
| Delivery definitions | Docker Compose, GitHub Actions, Prometheus, Grafana, Airflow DAGs, and Terraform cover local development and infrastructure scaffolding. |
| Proposed `v1.0.0` | Fresh LightGBM and CatBoost comparison, a verified scoring and review-queue backend, and an analyst frontend. The [MVP plan](docs/planning/mvp-plan.md) defines the release scope. |
| Post-MVP | Runtime AI-agent integration is tracked on the [post-release roadmap](docs/roadmap/ai-agent-integration.md). |

## Implemented capabilities

- **Prediction serving.** FastAPI serves LightGBM at `POST /predict` and CatBoost at `POST /predict/catboost`. The [API contract](docs/interfaces/prediction-api.md) describes their request and response formats.
- **ML and data.** The [ML pipeline](docs/architecture/ml-pipeline.md) and [data lakehouse](docs/architecture/data-lakehouse.md) cover feature processing, model experiments, and batch scoring.
- **Local development.** Run `uv run --no-sync vora-fds-dev` from the repository root after installing the project to start the CatBoost-only API with reload. The optional Docker Compose `integration` profile starts the local Kafka broker and UI. See the [local API guide](docs/operations/local-development.md#start-the-local-api-with-reload).
- **Monitoring.** FastAPI exposes `/health` and Prometheus metrics. The [monitoring and rollback guide](docs/operations/monitoring-and-rollback.md) covers model-labelled metrics and the Grafana dashboard definition.

## Architecture

### Current prediction path

```mermaid
flowchart LR
    T["Transaction features"] --> A["FastAPI prediction endpoint"]
    A --> P["LightGBM or CatBoost predictor"]
    B["Versioned model bundle and feature transformer"] --> P
    P --> R["Fraud score and prediction"]
    A --> M["Health and Prometheus metrics"]
```

See the [system design](docs/architecture/system-design.md) for serving, data and model boundaries. The v1.0.0 design retains a [versioned data lakehouse](docs/architecture/data-lakehouse.md) for reproducible datasets and connects it to the [end-to-end operational feedback flow](docs/architecture/system-design.md#proposed-v100-system-flow).

### Planned v1.0.0 review path

```mermaid
flowchart LR
    S["Scored transactions"] --> Q["Rank transactions in a closed window"]
    K["Available human review capacity K"] --> Q
    Q --> U["Analyst frontend with ranked queue and workload counts"]
```

## Fraud scoring and review capacity

Train fresh LightGBM and CatBoost candidates with the research-aligned pipeline and compare them on chronological splits under the same review budgets. Retain results from the existing bundles as historical evidence. Use Recall@K to measure the share of fraud captured within the queue and Precision@K to measure the share of reviewed transactions that are fraud. Compare uncapped threshold demand separately so the team can see when alerts exceed available capacity. See the [review-capacity integration plan](docs/planning/review-capacity.md).

## Security, data, and human oversight

The proposed queue prioritizes work for a human analyst. The release scope excludes automated declines and external actions. Demo and replay inputs must be synthetic or otherwise permitted. Review data and model-artifact rights, credential exposure, and the exact disclosure scope before publication. The [MVP plan](docs/planning/mvp-plan.md#evidence-and-publication) records these checks separately from release acceptance and operational deployment.

## AWS deployment and CI/CD

[Terraform](terraform/) defines AWS infrastructure components and a development environment. [GitHub Actions](.github/workflows/ci.yml) runs model-free checks and builds the API and streaming images for code-affecting changes. The [local Compose guide](docs/operations/local-development.md) documents the local stack. The planned [AWS simulation](docs/architecture/aws-fraud-simulation.md) ties research-aligned S3 snapshots to FastAPI scoring and a capacity-limited review queue backed by RDS PostgreSQL. Live deployment and operational use require evidence for the exact candidate and target environment.

## Testing and evaluation

The [test suite](tests/) includes API, feature and artifact contract, model workflow, and monitoring checks. The [historical evidence](docs/evidence/legacy-readme.md) preserves earlier benchmark and validation results. The next evaluation will compare candidate models under the same time windows and review budgets, with separate unit checks and model-artifact integration checks. See the [evaluation scope](docs/planning/review-capacity.md#fresh-training-and-evaluation).

Run the [unit tests](tests/unit/) with `uv run --no-sync pytest tests/unit`.
The [local development guide](docs/operations/local-development.md#model-free-checks)
lists the CI command and the requirements for model integration tests.

## Technology stack and repository layout

| Path | Purpose |
| --- | --- |
| `src/vora_fds/serving/` | FastAPI, streaming, prediction, and runtime metrics |
| `src/vora_fds/` | Installed data, training, evaluation, bundle, and reporting modules |
| `src/ml/training/` | Legacy serialized transformer import compatibility |
| `configs/`, `lakehouse/` | Optional CatBoost feature YAML and data stages. The locked environment uses [built-in feature defaults](docs/architecture/repository-layout.md#configuration) because it does not include PyYAML. |
| `artifacts/models/`, `artifacts/metrics/`, `model_artifacts/` | New serving bundles, writable metrics, and legacy bundles |
| `monitoring/` | Prometheus and Grafana configuration |
| `deploy/docker/` | API and streaming image definitions |
| `orchestration/`, `terraform/` | Airflow and AWS infrastructure |
| `tests/`, `notebooks/` | Python verification and historical research exploration |
| `docs/` | Architecture, API contracts, operations, evidence, and release plans |

The [repository layout and migration map](docs/architecture/repository-layout.md) records the `src/` migration and the remaining cutover checks.

## Local setup

For Python development in WSL, follow the [Python 3.12 and uv setup](docs/operations/local-development.md#local-python-environment).

Prepare the LightGBM bundle required at API startup and the CatBoost bundle if using its route. Then start the standalone API from the repository root. [Artifact availability](docs/operations/local-development.md#artifact-availability)

```bash
docker compose up --build api
```

In a second terminal, check the service response:

```bash
curl -fsS http://localhost:8000/health
```

Open the [local interactive API docs](http://localhost:8000/docs) for request examples. The [local development guide](docs/operations/local-development.md) covers the remaining setup.

## Current limitations

- The v1.0.0 scoring contract, review queue, and frontend are planned.
- Historical evidence applies to the assessed model bundles and environments. Fresh capacity-based evaluation and integrated acceptance remain pending.
- The local stack is the documented setup for development. AWS deployment and live transaction use require separate verification and approval.

## Roadmap

1. Verify the `v0.5.0` bundles and record the rollback rehearsal and acceptance.
2. Compare LightGBM and CatBoost at the approved review budget, then verify the scoring and queue APIs.
3. Verify Kafka event scoring and Airflow orchestration with fresh PostgreSQL metadata storage. See the [integration plan](docs/planning/event-processing-and-orchestration.md).
4. Build the frontend against the accepted contract and validate the integrated workflow.
5. Complete the credential, rights, publication and release checks before the Owner-approved stable release.

Follow the [MVP plan](docs/planning/mvp-plan.md) and [planning issue #88](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/88).

## Engineering and Governance

| Framework | Verified published version | Vora FDS status |
| --- | --- | --- |
| AI/ML Engineering Framework | `v3.0.0` | Used for planning. Project acceptance is pending. |
| AI Agent Governance Framework | `v3.2.0` | Project instructions are prepared. Tool-path verification and acceptance are pending. |
| Account repository governance | `v1.2.0` | Latest stable release selected. Central and repository review activation evidence is pending. |

See the [framework adoption record](docs/planning/framework-adoption.md) for exact pins, review criteria, and verification evidence.

## Documentation

- [System architecture](docs/architecture/system-design.md) and [repository layout](docs/architecture/repository-layout.md)
- [Current prediction API](docs/interfaces/prediction-api.md), [legacy API snapshot](docs/evidence/legacy-prediction-api.md), and [API migration plan](docs/planning/api-migration.md)
- [MVP release plan](docs/planning/mvp-plan.md) and [review-capacity integration](docs/planning/review-capacity.md)
- [Framework adoption](docs/planning/framework-adoption.md) records the assessed releases, how Vora FDS applies them, and the verification status.
- [Engineering references](docs/references.md) and [previous project overview](docs/evidence/legacy-readme.md)

## About Vora

Vora is an independent engineering portfolio brand created by [Chathuranga Sudusinghe](https://github.com/chathuranga-sudusinghe), focusing on applied AI, machine learning, and production-oriented software engineering.

Vora is not a registered company or commercial entity. Business environments and organizational scenarios represented in its projects are simulated for engineering and demonstration purposes.

The underlying software systems are real engineering implementations designed with production-oriented architecture, security, testing, scalability, maintainability, and cloud deployment practices.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [agent instructions](AGENTS.md). Work integrates into `dev`. The `main` branch is reserved for approved stable releases.

## License

Eligible original Vora Fraud Detection System material in revisions carrying the [Proprietary Software License - All Rights Reserved](LICENSE) is governed by that license. Valid earlier grants remain in effect. See the [historical MIT notice](docs/evidence/historical-mit-license.md). Third-party datasets, model artifacts, and separately licensed material remain subject to their own terms. See the [MVP plan](docs/planning/mvp-plan.md#evidence-and-publication) for the publication decision.
