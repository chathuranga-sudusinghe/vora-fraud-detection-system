# System design

For v1.0.0 scope and acceptance criteria, see the [MVP release plan](../planning/mvp-plan.md). The serving and data boundaries establish the existing baseline.

## Serving boundary

FastAPI receives transaction feature inputs and routes requests to the existing LightGBM or CatBoost predictor. Each predictor applies its persisted feature transformer and uses its own model artifact and threshold. The API returns the existing scoring response and records model-aware metrics. See the [prediction API](../interfaces/prediction-api.md).

## Data and model boundary

The local lakehouse separates data stages and transformation code. Training runs and historical evidence remain separate from serving. The serving process reads versioned bundles. See the [data lakehouse](data-lakehouse.md) and [ML pipeline](ml-pipeline.md).

## Proposed v1.0.0 system flow

The design starts with the analyst's decision: which transactions should be reviewed when the team can investigate at most `K` cases in a closed window? Evaluate data quality, scoring, ranking, API, analyst workflow, and recovery together. The workflow remains advisory.

```mermaid
flowchart LR
    U["Frontend or replay client"] --> API["FastAPI validates and publishes"]
    API --> K["Kafka transaction topic"]
    API --> A["202 Accepted and status link"]
    K --> W["Worker scores with one approved bundle"]
    W --> DB["PostgreSQL scoring result"]
    DB --> G["FastAPI status and score lookup"]
    K --> R["Permitted input archived in lakehouse"]
    DB --> O["Airflow snapshot and review-window jobs"]
    R --> O
    O --> Q["Closed-window queue in PostgreSQL"]
    Q --> UI["Analyst frontend through FastAPI"]
    O --> C["Versioned features, scores and verified outcomes"]
    C --> M["Owner-run training and protected evaluation"]
    M -. "approved bundle" .-> W
```

FastAPI accepts submissions and exposes scoring results and closed review queues. Kafka durably buffers validated events for the worker. The worker scores with the approved bundle and commits a result in PostgreSQL before advancing its consumer offset. Airflow schedules archival, snapshot publication and review-window close. See the [lakehouse design](data-lakehouse.md), [event processing plan](../planning/event-processing-and-orchestration.md), and [review-capacity plan](../planning/review-capacity.md).

Treat payments fraud guidance and a live product's review workflow as separate evidence. AWS illustrates event ingestion, scoring, and analytical storage boundaries. Stripe Radar illustrates a prioritized queue for human review. Vora Fraud Detection System (Vora FDS) adapts those patterns to advisory scoring and its research-defined review capacity. The planned v1.0.0 demonstration uses permitted replay or synthetic inputs. [AWS payments fraud prevention guidance](https://docs.aws.amazon.com/solutions/payments-fraud-prevention-on-aws/) · [Stripe transaction reviews](https://docs.stripe.com/radar/transaction-reviews)

The [AWS simulation design](aws-fraud-simulation.md) maps these paths to S3 for analytical snapshots, ECS for scoring, and RDS PostgreSQL for online state. Its replay checks cover the complete scoring, archival and review loop.

## Systems-thinking decisions and feedback

| Framework responsibility | Vora FDS decision or evidence |
| --- | --- |
| REQ, ARCH, RISK — intended use and system boundary | Declare permitted data, analyst responsibility, review capacity, approved exposure, failure consequences, and fallbacks before choosing infrastructure or relying on a queue. |
| DATA, INT — versioned data and interfaces | Connect source and snapshot IDs to features, splits, a model bundle, a queue policy, and an API response. Verify malformed inputs, duplicate events, late arrivals, and failed writes across boundaries. |
| EXP, EVAL — comparison and integrated verification | Compare LightGBM and CatBoost under the same budgets and temporal conditions. Confirm that ranking, API, frontend, and analyst workflow satisfy the same intended-use criteria. Keep independent holdout evidence protected. |
| REL, DEP, OPS, CHANGE — acceptance, operation, and recovery | Record acceptance for the exact candidate and its environment. Monitor freshness, rejected data, backlog, budget use, and service failures. Reopen the affected requirement when evidence changes and verify the restoration path before relying on it. |

For example, when arrivals increase, a fixed threshold may create more demand than the team can review. Vora FDS keeps actual queue selection within `K`, reports deferred work separately, and uses workload evidence to revisit capacity assumptions and the policy. A stale or incomplete dataset must surface as a visible failure with a known last-good snapshot. This is an application of the framework's integrated engineering flow and lifecycle decisions. [Framework methodology](https://github.com/chathuranga-sudusinghe/ai-ml-engineering-framework/blob/88e7282fa96a0220a0846884f336ae12cbb0afe8/framework/README.md) · [Lifecycle and dependencies](https://github.com/chathuranga-sudusinghe/ai-ml-engineering-framework/blob/88e7282fa96a0220a0846884f336ae12cbb0afe8/framework/lifecycle.md)

## Operations

The local stack uses Docker Compose. Grafana and Prometheus provide monitoring configuration, while Terraform holds the AWS infrastructure definitions. Deployment and operational reliance require separate evidence for the exact release candidate. See [local development](../operations/local-development.md) and [monitoring and rollback](../operations/monitoring-and-rollback.md).
