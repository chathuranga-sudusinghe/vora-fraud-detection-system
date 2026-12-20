# Historical Feature Engineering Proposal

Historical feature-engineering plan. See the [rollback evidence record](../evidence/legacy-rollback-baseline.md) for v0.5.0 and the [review-capacity plan](review-capacity.md#fresh-training-and-evaluation) for the planned v1.0.0 methodology.

## Purpose

The proposal defined a feature pipeline for comparing a new fraud-scoring candidate with the legacy LightGBM baseline. It called for preserving the baseline bundle and `/predict` behavior during the comparison.

Phase 1 is planning and configuration only. No model training, artifact generation, feature-engineering implementation, threshold change, or API behavior change is included in this phase.

## Historical LightGBM Baseline

The persisted LightGBM bundle was the serving baseline when the proposal was written.

- Baseline model: LightGBM classifier
- Runtime feature contract: 445 ordered features
- Runtime artifacts:
  - `model_artifacts/fraud_lgbm_v1.joblib`
  - `model_artifacts/feature_transformer_v1.joblib`
  - `model_artifacts/feature_columns_v1.json`
  - `model_artifacts/metadata_v1.json`
  - `model_artifacts/threshold_v1.json`
- Historical API behavior: `/predict` used the persisted LightGBM transformer, ordered feature contract, model, and threshold.

The persisted runtime contract had 445 features. At the time of the audit, fresh feature engineering produced 438. The compatibility path filled these seven missing UID-related features with zeros:

- `uid_time_to_next`
- `uid_time_from_prev`
- `uid_txn_count`
- `uid_amt_mean`
- `uid_amt_std`
- `uid_amt_median`
- `uid_amt_deviation`

This compatibility behavior keeps legacy LightGBM inference working, but it should not be treated as the long-term feature-engineering design.

## Motivation for a Separate Feature Pipeline

The candidate feature pipeline is needed to create a reproducible, explicit, and leakage-safe feature contract for future model development.

The candidate work should address:

- the mismatch between the persisted LightGBM contract and fresh source-generated features
- zero-filled UID fallback behavior
- unclear handling of missing and unseen values
- future-data leakage risk in time-direction features
- fragmented one-row pandas transformations in the current inference path
- a lack of explicit versioned configuration for feature design

The persisted LightGBM bundle was the baseline for the proposed comparison.

## Raw Input Column Strategy

The candidate pipeline should start from a documented raw input column policy.

Columns should be grouped as:

- required raw columns used by every candidate transform
- optional raw columns used when present
- ID columns retained for joins, audits, or traceability but excluded from model training unless explicitly engineered
- ignored columns that must not become model features
- leakage-risk columns that require special review before use

The raw strategy should avoid silently depending on notebook-only columns or runtime-generated compatibility columns.

## Data Preprocessing Strategy

Numerical missing values:

- Fit median imputers on training data only.
- Apply train medians to validation, test, batch, and API inference.
- Add missing-value indicator features where missingness is plausibly predictive.

Categorical missing values:

- Replace missing categorical values with `__MISSING__`.
- Treat missing as an explicit category instead of relying on implicit null behavior.

Unseen categorical values at inference:

- Map categories not observed during training to `__UNKNOWN__`.
- Keep unknown handling deterministic and versioned in the candidate transformer.

## Feature Engineering Strategy

Safe time features:

- derive `hour`, `day`, and other time parts from transaction time when available
- use only information available at the prediction timestamp
- support time-since-previous-event features when they are computed from past data only
- avoid future-looking features such as `uid_time_to_next`

UID, card, address, and email identity features:

- build stable identity keys from available card, address, and email fields
- keep helper identity columns out of the final model contract unless intentionally included
- document each derived identity feature and its source columns

Past-data-only historical aggregations:

- transaction count by identity
- amount mean, median, standard deviation, minimum, and maximum by identity
- amount deviation from historical identity mean
- time since previous known transaction by identity
- optional rolling-window aggregates after leakage review

Frequency encoding:

- fit frequency maps on training data only
- apply maps to validation, test, and inference
- use a deterministic fallback for missing and unknown categories
- keep frequency maps serialized with the candidate transformer

Categorical encoding:

- use explicit missing and unknown categories
- preserve LightGBM-compatible categorical handling where appropriate
- consider frequency encoding for high-cardinality categorical fields
- avoid per-request category discovery

Numerical transformations:

- consider log transformations for highly skewed values such as transaction amount
- consider ratio and deviation features when business-meaningful
- fit clipping or scaling parameters on training data only if used
- keep final dtypes deterministic

## Leakage Prevention Rules

The candidate feature pipeline must follow strict leakage controls:

- Use a time-based split.
- Do not use future information to create training, validation, test, or inference features.
- Avoid `uid_time_to_next` because it depends on future transaction timing.
- Fit encoders, imputers, frequency maps, aggregation maps, and thresholds on training data only.
- Do not compute behavioral aggregations over the full dataset before splitting.
- Keep notebook-derived exploratory features out of the production feature contract unless reimplemented in leakage-safe source code.

## Proposed LightGBM Candidate

The first candidate model should be LightGBM.

LightGBM should remain the main candidate because:

- the current legacy LightGBM baseline already uses LightGBM
- it is strong for tabular fraud classification
- it handles non-linear relationships well
- it provides fast inference
- it supports a fair comparison where the main change is the feature pipeline

Optional later comparisons:

- XGBoost, if a second gradient-boosted tree baseline is useful
- CatBoost, if categorical handling and dependency impact are acceptable

Linear Regression should not be used as a baseline. Fraud detection is a binary classification problem with imbalance, non-linear feature interactions, and threshold-driven decisions. The appropriate baseline is the historical LightGBM model.

## Possible Deep Learning Research Extension

The proposal called for stabilizing the feature contract, training a LightGBM candidate, and comparing it against the persisted LightGBM baseline before exploring deep learning.

After the candidate is stable, a later research extension can explore Deep Learning approaches such as:

- MLP for tabular features
- Autoencoder anomaly detection
- sequence model using UID or card transaction history
- Transformer, TabTransformer, or FT-Transformer style tabular models

The proposal deferred deep learning research for these reasons:

- the candidate feature contract must be stable first
- LightGBM is stronger and simpler for tabular baseline comparison
- Deep Learning needs more careful data representation, validation, and latency review

V3 evaluation rules:

- compare against both the baseline and the candidate
- use the same time-based split
- measure PR-AUC, recall, precision, alert rate, and latency
- do not promote unless the model improves business-relevant fraud metrics and passes production feasibility review

## Evaluation Plan

The proposed comparison used the persisted LightGBM baseline on the same frozen validation and test windows.

Required metrics:

- ROC-AUC
- PR-AUC
- recall
- precision
- F1-score
- alert rate
- confusion matrix
- selected threshold
- latency comparison

Threshold tuning:

- tune thresholds on validation data only
- report final metrics on test data using the selected threshold
- preserve threshold metadata with the candidate artifacts

Latency comparison:

- compare feature transformation latency for the baseline and candidate
- compare model inference latency
- compare total prediction-path latency
- report p50, p95, and p99 where benchmarked

## Artifact Versioning Plan

Candidate artifacts should be created only after the candidate training and evaluation are implemented.

Proposed artifact names:

- `model_artifacts/fraud_lgbm_v2.joblib`
- `model_artifacts/feature_transformer_v2.joblib`
- `model_artifacts/feature_columns_v2.json`
- `model_artifacts/metadata_v2.json`
- `model_artifacts/threshold_v2.json`

Candidate metadata should include:

- model version
- feature engineering version
- ordered feature count
- ordered feature hash
- training data paths and hashes
- split strategy
- model parameters
- threshold strategy
- validation metrics
- test metrics
- git commit SHA
- package versions

## API Integration Plan

The existing `/predict` route should remain on the legacy LightGBM bundle until the candidate is explicitly validated and approved.

Planned integration:

- keep `/predict` using legacy LightGBM artifacts and legacy LightGBM threshold
- add `/predict/v2` later for explicit candidate inference
- load candidate artifacts separately from legacy LightGBM artifacts
- keep model-version selection explicit
- avoid silently replacing the production model

## Testing Plan

The proposal called for tests covering:

- feature contract count, order, and duplicate prevention
- transformer schema matching the feature contract JSON
- artifact loading for the candidate
- prediction output shape and probability range
- API behavior for `/predict/v2` after integration
- regression coverage for the LightGBM `/predict` endpoint
- baseline and candidate comparison reporting
- benchmark harness compatibility
- leakage guardrails for time-based and historical features

## Phase Roadmap

Phase 1: planning and configuration

- add the candidate planning document
- add the candidate feature-engineering YAML configuration
- do not implement, train, or generate artifacts

Phase 2: data and feature audit

- confirm raw, processed, curated, and split data lineage
- finalize the candidate raw input allowlist
- identify leakage-risk columns and notebook-only features

Phase 3: build the candidate feature pipeline

- implement a separate candidate transformer
- add deterministic preprocessing, encoding, and aggregation behavior
- add feature contract tests

Phase 4: train LightGBM candidate

- train the LightGBM candidate using the candidate transformer
- use a time-based split
- tune thresholds on validation only

Phase 5: evaluate and compare baseline and candidate

- score the baseline and candidate on the same validation and test windows
- compare quality metrics and latency
- document tradeoffs

Phase 6: create candidate artifacts

- save LightGBM candidate, transformer, feature contract, threshold, and metadata
- preserve legacy LightGBM artifacts unchanged

Phase 7: API integration

- keep `/predict` on the legacy LightGBM bundle
- add `/predict/v2` or another explicit version-selection path
- add API regression tests

Phase 8: production-readiness review

- review metrics, latency, feature contract, artifacts, tests, and rollback plan
- decide whether the candidate should remain experimental, run in parallel, or be promoted later

Phase 9: optional deep learning research

- explore Deep Learning only after the candidate is stable and evaluated
- compare any later research candidate against both the baseline and the candidate
- use the same time-based evaluation split
- require business-metric improvement and latency/deployment feasibility before promotion
