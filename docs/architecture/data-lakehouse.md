# Data lakehouse

Target release: Vora Fraud Detection System (Vora FDS) `v1.0.0`.

## Existing baseline

The repository separates `lakehouse/raw/`, `lakehouse/processed/`, `lakehouse/curated/`, and `lakehouse/splits/` from [transformation code](../../lakehouse/transformations). The existing pipelines read and write Parquet for intermediate and feature-ready data. The existing [ML pipeline](ml-pipeline.md) and historical model artifacts define the compatibility baseline.

## Proposed v1.0.0 design

Keep the current directory contracts and name the logical stages by responsibility. The Medallion pattern calls these Bronze, Silver, and Gold. Vora FDS uses descriptive stage names to match the existing repository and reviews the data contracts independently of the naming convention. Dataset snapshots and lineage support reproducible replay. [Databricks Medallion pattern](https://docs.databricks.com/aws/en/lakehouse/medallion#medallion-architecture-as-a-data-design-pattern)

| Layer | Existing path | Proposed contract |
| --- | --- | --- |
| Raw source capture | `lakehouse/raw/` and `lakehouse/external/` | Preserve authorized source files or event envelopes with source identity, ingestion time, event time, version, and checksum. Keep protected data outside Git. Apply the applicable retention and deletion policy. |
| Validated transactions and events | `lakehouse/processed/` | Validate schemas, normalize fields, and deduplicate by the agreed event identity. Record rejected records by reason and keep any sensitive quarantine in a restricted location. Preserve event time and ingestion time separately so replay and late-arrival decisions are traceable. |
| Curated features and evaluation datasets | `lakehouse/curated/` and `lakehouse/splits/` | Publish versioned, point-in-time feature datasets, chronological split manifests, and closed-window evaluation or replay outputs. Verify feature order and label maturity. Restrict holdout access and keep historical snapshots intact within retention rules. |

Kafka retains accepted transaction events for a configured replay period. An archival consumer publishes permitted events to raw storage. Airflow schedules reconciliation, score export, validation, snapshot publication, and closed-window finalization. The worker writes operational score and status records to PostgreSQL. Airflow metadata uses separate storage and access. See the [event processing plan](../planning/event-processing-and-orchestration.md).

### Snapshot and lineage contract

Record dataset ID, schema and feature contract, source revisions and checksums, event and ingestion time bounds, partition and split boundaries, transformation revision, run ID, input/output and rejection counts, and the identities of dependent artifacts. Record event offsets where they are applicable. Use metadata and protected references rather than raw data in evidence and logs.

Stage each dataset output, verify its invariants, and publish an immutable manifest only after the referenced files are durable. Retries must resolve to the same committed snapshot for the same input and rules. Readers resolve an approved manifest and ignore partial output. Verify atomic publication and failure recovery on the actual storage backend. Use an atomic local publish step for local runs and a tested conditional metadata update or table catalog for object storage.

### Format and storage decision

Use Parquet with versioned manifests and controlled writers for the v1.0.0 baseline. This preserves the current pandas/PyArrow workflow and allows focused replay and compatibility checks. Use local storage for development. The [AWS simulation](aws-fraud-simulation.md) maps the same snapshot contract to private Amazon S3. Evaluate catalog requirements separately before enabling wider access.

Evaluate Apache Iceberg when an assessed requirement calls for transactional concurrent writers, table-level snapshots and rollback, or schema and partition evolution across engines. Compare operational overhead and verified engine/catalog compatibility before adoption. The v1.0.0 plan makes neither a catalog nor a distributed engine a prerequisite for the local workflow. [Apache Parquet overview](https://parquet.apache.org/docs/overview/) · [Apache Iceberg reliability and performance](https://iceberg.apache.org/docs/latest/#reliability-and-performance)

## Research flow and training evidence

Use the study’s chronological order and reproduce its data-preparation checks before fitting Vora FDS candidates. For an authorized IEEE-CIS replay, preserve transaction and identity sources separately, then make a transaction-led left join on `TransactionID`. Verify key cardinality and row counts, preserve transactions with missing identity data, and keep labels separate from the model features. The study audited repeated feature vectors. Vora FDS deduplicates transport redelivery by event identity and retains legitimate distinct transactions with matching features. Publish feature and split manifests as Parquet snapshot metadata. [Research data preparation](https://github.com/chathuranga-sudusinghe/fraud-detection-review-capacity/blob/5d518fb47d556df78c362d33d2b9d120f44eb1fc/docs/data-preparation.md)

| Research partition | Original relative days | Role in the Vora FDS pipeline |
| --- | --- | --- |
| Train | 1–105 | Fit preprocessing and candidate LightGBM and CatBoost models using Train only. |
| Validation 1 (V1) | 106–126 | Select hyperparameters and perform early stopping. |
| Validation 2 (V2) | 127–154 | Calibrate where applicable, choose the threshold comparator, and evaluate the candidate capacity policy before freeze. |
| Protected Test | 155–182 | In the original study, open once after freeze for confirmatory evaluation. For a fresh Vora FDS confirmatory claim, freeze the feature, model, policy and evaluation specifications and use independently protected evidence. |

These dates describe the original research dataset. Declare new chronological boundaries for any other dataset. Store the source snapshot, split, transformer, feature schema, model and policy identifiers with the evaluation record. The Owner runs training and protected evaluation. An approved serving bundle carries the same feature contract that was evaluated offline. [Research temporal split](https://github.com/chathuranga-sudusinghe/fraud-detection-review-capacity/blob/5d518fb47d556df78c362d33d2b9d120f44eb1fc/docs/decisions/DR-001-temporal-split-strategy.md) · [Vora FDS review-capacity plan](../planning/review-capacity.md) · [AWS simulation](aws-fraud-simulation.md)

## Point-in-time features and outcome feedback

Historical features must reflect what the scoring system could have known at the time of the transaction. Use feature event time and data availability time to prevent later-arriving facts from leaking into earlier rows. Keep review dispositions and verified fraud outcomes separately versioned, with source and outcome availability. Missing or immature outcomes remain unresolved. Evaluate on eligible, matured labels and document how the reviewed population differs from the overall population. The [review-capacity plan](../planning/review-capacity.md) holds the comparison and capacity metrics. [Feast point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)

Retain permitted input fields and the scoring-time features or reproducible references needed for retraining. Join them to score evidence and verified outcomes using the source-scoped transaction identity. Version feature availability, outcome availability, and the accepted label policy. When feature or model performance drift is observed, first assess pipeline integrity and label maturity. If retraining is warranted, the Owner uses a new approved snapshot, evaluates candidates under the chronological protocol and review budget, and promotes a bundle only after acceptance.

## Lakehouse acceptance checks

- Verify that a permitted source can be replayed to the same accepted transaction and feature snapshots. Check counts, checksums, lineage, and whole-window outputs.
- Verify that malformed, duplicate, and late events follow the documented rules and cannot silently alter a closed review window. Incomplete writes must leave the prior committed snapshot readable.
- Compare point-in-time features and chronological splits against the approved contract. Keep data rights, holdout separation, label timing, and training–serving parity visible in the evidence.
- Verify that replay excludes features first available after scoring and leaves unverified or immature outcomes unresolved. Keep analyst dispositions distinguishable from verified fraud labels.
- Restore a prior snapshot and match it to the exact compatible model and review policy. Verify the recovery path with permitted inputs before release.
