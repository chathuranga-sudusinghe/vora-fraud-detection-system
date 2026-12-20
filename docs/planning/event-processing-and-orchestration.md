# Event processing and orchestration plan

Target release: Vora Fraud Detection System `v1.0.0`. Parent tracker: [#88](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/88). Status: implementation plan.

## Existing baseline

The default Compose stack starts FastAPI. The optional `integration` profile starts Kafka and Kafka UI. The existing streaming consumer forwards events to the prediction API and enables automatic offset commits. Reliable end-to-end delivery and queue persistence still need verification. The repository has a batch-scoring DAG, and the legacy scheduled retraining DAG is disabled. Airflow services and metadata storage belong to the v1.0.0 implementation. See [local development](../operations/local-development.md).

## Kafka scoring

FastAPI is the canonical ingress for the frontend and the replay client. It validates submissions and publishes the versioned input event to Kafka using the source-scoped `transaction_id` as the message key. The [submission idempotency contract](api-migration.md#submission-idempotency) reserves the source-scoped key and input fingerprint before publication. An accepted response requires the configured broker acknowledgement. Define broker persistence, replication, retention, and the failure scenarios each environment can recover from. See the [prediction contract](api-migration.md#proposed-v100-api).

The scoring worker consumes the event and writes the canonical result using a PostgreSQL unique constraint on the authorized source and `transaction_id`, with a canonical input fingerprint. Enforce uniqueness on the atomic write so concurrent workers cannot create duplicate results. [PostgreSQL unique constraints](https://www.postgresql.org/docs/current/ddl-constraints.html#DDL-CONSTRAINTS-UNIQUE-CONSTRAINTS) Repeated delivery with identical input reuses a committed result. Conflicting input for the same identity is recorded separately and cannot overwrite the original result. Commit each partition's offset only through the last durably handled event. A crash before the database commit allows reprocessing. A crash after the commit but before the offset advances allows redelivery and reuse of the stored result. Record a lookup-visible terminal failure for valid transaction identities and preserve a durable disposition for malformed events before advancing their offsets. Bound transient retries and verify restarts and partition rebalances.

Track consumer lag, scoring errors, retry and dead-letter counts, and score-to-queue delay. Kafka delivers events; the closed-window ranking applies the configured review cap and late-event rules from the [review-capacity plan](review-capacity.md). Verify the local broker with synthetic inputs first. For a separately approved shared environment, verify access, transport security, and durability. [Kafka delivery semantics](https://kafka.apache.org/37/design/design/#message-delivery-semantics)

## Airflow and PostgreSQL

Provision a fresh PostgreSQL metadata database and a dedicated Airflow role. Initialize it using the selected Airflow version's migration procedure. Inject fresh credentials at runtime and keep secrets out of Compose files, DAGs, and logs. Keep scoring results and review queues in a separate application database and role. The Airflow database is for orchestration metadata.

Archive permitted raw transaction events with a dedicated Kafka consumer and independent offsets. Advance archival offsets after durable publication and alert on lag before source retention can remove unread events. Reconcile committed scores and accepted event identities with the archive. Preserve authorized scoring-time inputs or a reproducible feature reference when the transaction envelope alone is insufficient.

Schedule Airflow jobs with explicit data intervals. Archive permitted score records from PostgreSQL, combine them with committed input snapshots and independently verified outcomes, and publish validated lakehouse manifests. Finalize each closed review window under its agreed late-arrival policy and publish at most `K` selected transactions. Rerunning a window with the same inputs and policy must reproduce the same queue. Keep training, protected evaluation, and promotion as separately authorized Owner operations. [Airflow PostgreSQL setup](https://airflow.apache.org/docs/apache-airflow/stable/howto/set-up-database.html) · [Airflow task design](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html#creating-a-task)

## Legacy credential disposition

The obsolete Airflow Compose file is absent from the working tree. The credential finding remains reachable in Git history. The v1.0.0 environment starts fresh and excludes legacy credentials, roles, and database state. Confirm that the legacy credential is unusable wherever it may have been configured. Before publication, the Owner decides whether to remove the affected history and separately approves any rewrite, including the affected refs and release evidence. Recheck the actual public candidate and keep credential values out of documents, issues, and review prompts. [GitHub sensitive-data guidance](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)

## Acceptance criteria

- [ ] Synthetic checks cover invalid input, matching and conflicting retries, crashes before and after score commit, and recovery without duplicate scores.
- [ ] Archive recovery checks reconcile permitted inputs, score records and verified outcomes after a simulated interruption.
- [ ] Airflow starts against a freshly initialized database and completes one authorized synthetic or replay run. A retry produces the same closed-window queue without duplicates and with at most `K` transactions selected.
- [ ] The backend exposes the accepted queue snapshot and the frontend reports its budget, selected and deferred counts.
- [ ] The Owner records the legacy credential disposition and verification scope before any public visibility decision.
