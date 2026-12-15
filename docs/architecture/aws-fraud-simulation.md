# AWS fraud detection simulation

AWS (Amazon Web Services) hosts the planned replay environment.

Target release: Vora Fraud Detection System `v1.0.0`. Status: proposed deployment and acceptance design.

## AWS responsibilities

| Component | Role in the simulation |
| --- | --- |
| Amazon S3 (Simple Storage Service) | Private lakehouse storage for raw events, validated transactions, curated Parquet features, and snapshot manifests. Keep approved serving artifacts separate from protected evaluation data. |
| Amazon ECS (Elastic Container Service) | Run the FastAPI service and Kafka scoring worker as separate workloads with the worker loading one approved model bundle. Start with the existing Terraform definitions in the [local repository](../../terraform/). |
| Amazon RDS (Relational Database Service) for PostgreSQL | Hold online transaction references, persisted scores, and closed review windows. If Airflow shares the instance in the simulation, give it a fresh metadata database and a dedicated role. |
| Kafka and Airflow | Kafka buffers and replays transaction events. Airflow prepares analytical snapshots and finalizes review windows. Verify the local broker and DAGs first and select their AWS hosting before provisioning. |

The existing Terraform module list includes S3 and ECS. It has no dedicated RDS module. Verify the actual plan and environment configuration before estimating deployment readiness. AWS architecture guidance separates the online scoring and analytical storage paths. Vora adapts that boundary to its FastAPI, Kafka, and PostgreSQL contracts. [AWS fraud prevention guidance](https://docs.aws.amazon.com/solutions/payments-fraud-prevention-on-aws/) · [Amazon S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html) · [Amazon ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/Welcome.html) · [Amazon RDS for PostgreSQL](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/CHAP_PostgreSQL.html)

## Transaction scoring and evidence flow

The frontend and synthetic replay client submit transactions to the same FastAPI route. FastAPI validates each submission, publishes it to Kafka, and returns `202 Accepted` after Kafka confirms durable admission. The caller polls the supplied result link. The scoring worker loads one approved model bundle and stores a score or terminal failure in PostgreSQL before committing the Kafka consumer offset. See the [system diagram](system-design.md#proposed-v100-system-flow) and [prediction contract](../planning/api-migration.md#proposed-v100-api).

A separate archival consumer copies permitted input events to private Amazon S3. Airflow schedules reconciliation and publication of Parquet snapshots that link permitted inputs and point-in-time features to committed scores and later verified outcomes. Airflow also materializes closed review windows of at most `K` cases in PostgreSQL. The frontend reads each queue through FastAPI. [Archive and orchestration contracts](../planning/event-processing-and-orchestration.md#airflow-and-postgresql)

## Deployment and verification sequence

1. Run a local synthetic replay through FastAPI. Check durable acceptance, status polling, duplicate delivery, worker restart before and after result persistence, and deterministic queue ranking before adding cloud dependencies.
2. Review the AWS configuration before provisioning an isolated simulation environment. Verify private S3 and database access, encryption, workload identities, secret injection, cost and teardown together. Use the same snapshot schema locally and on AWS. Publish S3 manifests after files are durable, using a conditional create and a conditional update if a current-snapshot pointer is used. Test that incomplete uploads and competing publications leave the last good snapshot readable. [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)
3. Repeat the same permitted replay on AWS. Record the image digest, model and policy revisions, S3 snapshot identifier, replay rate, submission latency, time to score and error rate, Kafka lag, score-to-queue delay, and queue counts. Agree on workload and latency targets before the run. Demonstrate recovery after an interrupted replay and compare the local and AWS results against the agreed contract.
4. Verify that an approved model bundle maps to the chronological splits and selection evidence described in the [lakehouse design](data-lakehouse.md#research-flow-and-training-evidence). Use synthetic data for the public simulation unless the dataset and model artifact are separately cleared. Synthetic replay demonstrates system behavior. Evaluate model quality on permitted labeled data under the [review-capacity plan](../planning/review-capacity.md).

Deployment approval and captured evidence apply to the exact environment and revision tested. The simulation returns scores and review priorities for humans and triggers no payment actions.
