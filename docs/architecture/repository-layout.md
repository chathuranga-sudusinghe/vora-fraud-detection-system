# Repository layout and migration map

The v0.5.0 layout prepares the rollback baseline for the v1.0.0 upgrade. See the [rollback evidence](../evidence/legacy-rollback-baseline.md) for candidate status and the [MVP release plan](../planning/mvp-plan.md) for product scope.

Use descriptive names for maintained folders and files. Markdown documents use lowercase kebab-case, and Python modules use lowercase snake_case. Release versions belong in document metadata, release records, and explicit compatibility contracts. Historical evidence retains the names, model identifiers, and commands that applied when it was collected.

## Directory responsibilities

| Path | Responsibility |
| --- | --- |
| `src/vora_fds/serving/` | FastAPI, streaming, prediction, and runtime metrics |
| `src/vora_fds/features/`, `src/vora_fds/training/`, `src/vora_fds/evaluation/` | Feature preparation, model training, and evaluation |
| `src/vora_fds/experiments/` | Experimental comparisons and tuning |
| `src/fraud_detection/features/`, `src/ml/training/` | Legacy serialized transformer import paths |
| `configs/catboost_features.yaml` | Optional feature overrides for CatBoost transformer construction when PyYAML is installed |
| `src/vora_fds/serving/telemetry/` | Python metrics, logging, health, and drift helpers |
| `monitoring/` | Prometheus and Grafana configuration |
| `lakehouse/`, `artifacts/models/`, `artifacts/metrics/`, `model_artifacts/` | Data pipeline paths, new serving bundles, runtime metrics, and legacy serving bundles |
| `src/vora_fds/data/`, `src/vora_fds/bundles/`, `src/vora_fds/reports/` | CLI entry points for data preparation, model bundles, and reports |
| `tests/` | Regression, benchmark and evaluation checks |
| `docs/architecture/`, `docs/interfaces/`, `docs/operations/`, `docs/planning/`, `docs/evidence/`, and `docs/roadmap/` | System design, published interface shape, operating guides, forward plan, prior results, and future work |
| `docs/references.md` | Authoritative sources and their use in engineering decisions |

## Data to serving flow

1. Run data preparation through `src/vora_fds/data/`. The inputs and outputs follow the stages under `lakehouse/`.
2. Use `src/vora_fds/features/` for feature preparation, `src/vora_fds/training/` for fitted models, and `src/vora_fds/evaluation/` for metrics and threshold policy. Experiment workflows live under `src/vora_fds/experiments/`.
3. Create and validate candidate bundles through `src/vora_fds/bundles/`. Use `src/vora_fds/reports/` to generate experiment reports. Keep rehearsal outputs under `tmp/`.
4. Serve an accepted CatBoost bundle from `artifacts/models/catboost/` through `src/vora_fds/serving/`.

## Installed package

Install the `vora-fraud-detection-system` distribution before invoking CLI modules with `python -m vora_fds.<group>.<module>`. The `src/` layout lets regular installations exercise the distributed package without the checkout shadowing it. Run repository data and bundle commands from the repository root after installation. Runtime agents and the historical neural-network experiment are outside the rollback release scope.

## Configuration

The locked environment and runtime images do not include PyYAML, so new
transformers use the built-in feature defaults. The runtime images also omit
the checkout's `configs/` directory. The settings consumed from
`configs/catboost_features.yaml` match the built-in defaults.

With PyYAML installed, the transformer constructor reads
`configs/catboost_features.yaml` or an explicitly supplied config path. If the
file exists, its top-level keys override the built-in defaults. Serving
loads the fitted transformer from the selected bundle.

The API reads `FDS_SCORING_MODE` and `FDS_MODEL_ROOT` from the environment.
See the [local development guide](../operations/local-development.md#artifact-availability)
for the accepted modes, bundle paths, and defaults.

## Compatibility boundaries

- Use `POST /predict` for LightGBM and `POST /predict/catboost` for CatBoost. The application release version is independent from the model identifiers. See the [API migration plan](../planning/api-migration.md) for the v1.0.0 HTTP contract.
- New bundles use transformer classes from `vora_fds.features`. The installed `fraud_detection.features.catboost_features.CatBoostFeatureTransformer` path resolves to the canonical CatBoost class. The `fraud_detection.features.lightgbm_features.FraudFeatureEngineeringEngine` and `ml.training.feature_engineering.FraudFeatureEngineeringEngine` paths resolve to the canonical LightGBM class. The Owner verifies the supported v0.5.0 rollback bundle separately.
- Use `artifacts/models/catboost/` for the canonical CatBoost serving bundle and `model_artifacts/` for the legacy LightGBM bundle. Local rehearsal outputs belong under `tmp/`.
- Historical evidence records the bundle filenames and model IDs used at the time. The v0.5.0 rollback configuration uses the canonical CatBoost bundle layout and the recorded candidate ID.
- Both Docker builds use the repository root as context. The Dockerfile paths are `deploy/docker/api.Dockerfile` and `deploy/docker/streaming.Dockerfile`. Local setup, CI, and the image definitions declare Python 3.12 and use `pyproject.toml` with `uv.lock`.

## Applied v0.5.0 layout changes

The tables in this section record the destinations used for v0.5.0. The active package moved from `src/fraud_detection/` to `src/vora_fds/` for v1.0.0.

| Previous path | Current path |
| --- | --- |
| `api/` | `src/fraud_detection/serving/` |
| `api/Dockerfile` | `deploy/docker/api.Dockerfile` |
| `api/streaming/Dockerfile` | `deploy/docker/streaming.Dockerfile` |
| `lakehouse/transformations/{process_test_batch,transform_test_batch,run_batch_prediction}.py` | `src/fraud_detection/data/` |
| `ml/agents/`, `ml/explainability/`, `ml/registry/` | `src/fraud_detection/agents/`, `src/fraud_detection/explainability/`, `src/fraud_detection/registry/` |
| `ml/inference/predict_v2.py` | `src/fraud_detection/serving/predict_catboost.py` |
| `tests/test_predict_v2.py` | `tests/test_predict_catboost.py` |
| `monitoring/grafana/dashboards/model_v2_api_dashboard.json` | `monitoring/grafana/dashboards/fraud-inference.json` |
| `notebooks/03_model_v2_data_quality_audit.ipynb` | `notebooks/03_data_quality_audit.ipynb` |
| `configs/feature_engineering_v2.yaml` | `configs/catboost_features.yaml` |
| `scripts/create_model_v2_catboost_artifacts.py` | `src/fraud_detection/bundles/create_catboost_bundle.py` |
| `scripts/generate_model_v2_catboost_tuning_report.py` | `src/fraud_detection/reports/generate_catboost_tuning_report.py` |
| `scripts/generate_model_v2_controlled_weight_search_report.py` | `src/fraud_detection/reports/generate_controlled_weight_search_report.py` |
| `scripts/generate_model_v2_cost_sensitive_policy_report.py` | `src/fraud_detection/reports/generate_cost_sensitive_policy_report.py` |
| `scripts/generate_model_v2_deep_learning_baseline_report.py` | `src/fraud_detection/reports/generate_deep_learning_baseline_report.py` |
| `scripts/generate_model_v2_false_negative_analysis_report.py` | `src/fraud_detection/reports/generate_false_negative_analysis_report.py` |
| `scripts/generate_model_v2_final_policy_validation_report.py` | `src/fraud_detection/reports/generate_final_policy_validation_report.py` |
| `scripts/generate_model_v2_model_family_comparison_report.py` | `src/fraud_detection/reports/generate_model_family_comparison_report.py` |
| `scripts/generate_model_v2_recall_improvement_report.py` | `src/fraud_detection/reports/generate_recall_improvement_report.py` |
| `scripts/generate_model_v2_threshold_selection_report.py` | `src/fraud_detection/reports/generate_threshold_selection_report.py` |
| `scripts/smoke_check_model_v2_data_flow.py` | `src/fraud_detection/bundles/smoke_check_data_flow.py` |
| `scripts/validate_model_v2_catboost_artifacts.py` | `src/fraud_detection/bundles/validate_catboost_bundle.py` |
| `tests/test_feature_engineering_v2.py` | `tests/test_catboost_features.py` |
| `tests/test_model_v2_catboost_artifact_creation.py` | `tests/test_catboost_artifact_creation.py` |
| `tests/test_model_v2_catboost_artifact_validation.py` | `tests/test_catboost_artifact_validation.py` |
| `tests/test_model_v2_catboost_tuning.py` | `tests/test_catboost_tuning.py` |
| `tests/test_model_v2_catboost_tuning_report.py` | `tests/test_catboost_tuning_report.py` |
| `tests/test_model_v2_controlled_weight_search.py` | `tests/test_controlled_weight_search.py` |
| `tests/test_model_v2_controlled_weight_search_report.py` | `tests/test_controlled_weight_search_report.py` |
| `tests/test_model_v2_cost_sensitive_policy.py` | `tests/test_cost_sensitive_policy.py` |
| `tests/test_model_v2_cost_sensitive_policy_report.py` | `tests/test_cost_sensitive_policy_report.py` |
| `tests/test_model_v2_data_flow_smoke_check.py` | `tests/test_data_flow_smoke_check.py` |
| `tests/test_model_v2_deep_learning_baseline.py` | `tests/test_deep_learning_baseline.py` |
| `tests/test_model_v2_deep_learning_baseline_report.py` | `tests/test_deep_learning_baseline_report.py` |
| `tests/test_model_v2_false_negative_analysis.py` | `tests/test_false_negative_analysis.py` |
| `tests/test_model_v2_false_negative_analysis_report.py` | `tests/test_false_negative_analysis_report.py` |
| `tests/test_model_v2_final_policy_validation.py` | `tests/test_final_policy_validation.py` |
| `tests/test_model_v2_final_policy_validation_report.py` | `tests/test_final_policy_validation_report.py` |
| `tests/test_model_v2_model_family_comparison.py` | `tests/test_model_family_comparison.py` |
| `tests/test_model_v2_model_family_comparison_report.py` | `tests/test_model_family_comparison_report.py` |
| `tests/test_model_v2_recall_improvement.py` | `tests/test_recall_improvement.py` |
| `tests/test_model_v2_recall_improvement_report.py` | `tests/test_recall_improvement_report.py` |
| `tests/test_model_v2_threshold_selection_report.py` | `tests/test_threshold_selection_report.py` |
| `tests/test_threshold_evaluation_v2.py` | `tests/test_threshold_evaluation.py` |
| `tests/test_threshold_selection_v2.py` | `tests/test_threshold_selection.py` |
| `tests/test_train_lgbm_v2.py` | `tests/test_train_lgbm_candidate.py` |
| `tests/test_training_pipeline_v2.py` | `tests/test_train_catboost_pipeline.py` |
| `ml/inference/predict.py` | `src/fraud_detection/serving/predict_lightgbm.py` |
| `ml/monitoring/metrics_file_logger.py` | `src/fraud_detection/serving/telemetry/metrics_file_logger.py` |
| `ml/pipelines/inference_pipeline.py` | `src/fraud_detection/serving/inference_pipeline.py` |
| `ml/pipelines/streaming_inference_pipeline.py` | `src/fraud_detection/serving/streaming/inference_pipeline.py` |
| `ml/pipelines/training_pipeline.py` | `src/fraud_detection/training/train_legacy_lightgbm.py` |
| `ml/pipelines/training_pipeline_v2.py` | `src/fraud_detection/training/catboost_training.py` |
| `ml/training/evaluate.py` | `src/fraud_detection/evaluation/evaluate.py` |
| `ml/training/feature_engineering.py` | `src/fraud_detection/features/lightgbm_features.py` |
| `ml/training/feature_engineering_v2.py` | `src/fraud_detection/features/catboost_features.py` |
| `ml/training/train_lgbm.py` | `src/fraud_detection/training/train_lightgbm.py` |
| `ml/training/train_lgbm_v2.py` | `src/fraud_detection/training/train_lightgbm_candidate.py` |
| `ml/utils/run_manifest.py` | `src/fraud_detection/training/run_manifest.py` |
| `ml/utils/threshold.py` | `src/fraud_detection/evaluation/threshold.py` |
| `ml/utils/threshold_evaluation_v2.py` | `src/fraud_detection/evaluation/threshold_evaluation.py` |
| `ml/utils/threshold_selection_v2.py` | `src/fraud_detection/evaluation/threshold_selection.py` |
| `ml/experiments/model_v2_catboost_tuning.py` | `src/fraud_detection/experiments/catboost_tuning.py` |
| `ml/experiments/model_v2_controlled_weight_search.py` | `src/fraud_detection/experiments/controlled_weight_search.py` |
| `ml/experiments/model_v2_cost_sensitive_policy.py` | `src/fraud_detection/experiments/cost_sensitive_policy.py` |
| `ml/experiments/model_v2_deep_learning_baseline.py` | `src/fraud_detection/experiments/deep_learning_baseline.py` |
| `ml/experiments/model_v2_false_negative_analysis.py` | `src/fraud_detection/experiments/false_negative_analysis.py` |
| `ml/experiments/model_v2_final_policy_validation.py` | `src/fraud_detection/experiments/final_policy_validation.py` |
| `ml/experiments/model_v2_model_family_comparison.py` | `src/fraud_detection/experiments/model_family_comparison.py` |
| `ml/experiments/model_v2_recall_improvement.py` | `src/fraud_detection/experiments/recall_improvement.py` |
| `scripts/build_curated_dataset.py` | `src/fraud_detection/data/build_curated_dataset.py` |
| `scripts/ingest_raw_to_parquet.py` | `src/fraud_detection/data/ingest_raw_to_parquet.py` |
| `ml/inference/__init__.py` | `src/fraud_detection/features/__init__.py` |
| `ml/pipelines/__init__.py` | `src/fraud_detection/training/__init__.py` |
| `ml/utils/__init__.py` | `src/fraud_detection/evaluation/__init__.py` |
| `ml/monitoring/__init__.py` | `src/fraud_detection/serving/telemetry/__init__.py` |
| `ml/monitoring/data_drift.py` | `src/fraud_detection/serving/telemetry/data_drift.py` |
| `ml/monitoring/health.py` | `src/fraud_detection/serving/telemetry/health.py` |
| `ml/monitoring/logging_config.py` | `src/fraud_detection/serving/telemetry/logging_config.py` |
| `ml/monitoring/metrics.py` | `src/fraud_detection/serving/telemetry/metrics.py` |
| `ml/monitoring/model_metrics.py` | `src/fraud_detection/serving/telemetry/model_metrics.py` |
| `ml/monitoring/prediction_monitor.py` | `src/fraud_detection/serving/telemetry/prediction_monitor.py` |
| `ml/monitoring/tracing.py` | `src/fraud_detection/serving/telemetry/tracing.py` |

## Old to new paths

| Previous path | Current path |
| --- | --- |
| `AI_USAGE.md` | Historical disclosure for earlier releases, preserved in Git history and the existing `v0.1.0`, `v0.2.0-audited-baseline`, `v0.3.0`, and `v0.4.0` tags. The `v1.0.0` tool instructions are in `AGENTS.md`. |
| `docs/api.md` | `docs/interfaces/prediction-api.md` |
| `docs/architecture.md` | `docs/architecture/system-design.md` |
| `docs/data_feature_lineage_v2_audit.md` | `docs/evidence/feature-lineage.md` |
| `docs/data_lakehouse.md` | `docs/architecture/data-lakehouse.md` |
| `docs/feature_engineering_v2_plan.md` | `docs/planning/feature-engineering.md` |
| `docs/local_compose_v2.md` | `docs/operations/local-development.md` |
| `docs/ml_pipeline.md` | `docs/architecture/ml-pipeline.md` |
| `docs/model_v2_api_integration_plan.md` | `docs/planning/catboost-serving.md` |
| `docs/model_v2_api_smoke_test_results.md` | `docs/evidence/prediction-api-smoke-tests.md` |
| `docs/model_v2_catboost_artifact_promotion_plan.md` | `docs/planning/catboost-artifact-promotion.md` |
| `docs/model_v2_monitoring_rollback_plan.md` | `docs/operations/monitoring-and-rollback.md` |
| `docs/model_v2_monitoring_smoke_test_results.md` | `docs/evidence/monitoring-smoke-tests.md` |
| `docs/model_v2_production_readiness_report.md` | `docs/evidence/catboost-readiness.md` |
| `docs/model_v2_threshold_evaluation.md` | `docs/evidence/threshold-evaluation.md` |
| `docs/planning/v1.0.0-mvp-plan.md` | `docs/planning/mvp-plan.md` |
| `docs/reports/current_project_repository_audit.md` | `docs/evidence/repository-audit.md` |
| `docs/reports/feature_contract_reconciliation.md` | `docs/evidence/feature-contract-reconciliation.md` |
| `docs/reports/ieee-cis-fraud-detection-notebook-score.png` | `docs/evidence/assets/ieee-cis-fraud-detection-notebook-score.png` |
| `docs/reports/ieee-cis-fraud-detection-submission-score.png` | `docs/evidence/assets/ieee-cis-fraud-detection-submission-score.png` |
| `docs/reports/lightgbm_baseline_reconciliation.md` | `docs/evidence/lightgbm-baseline-reconciliation.md` |
| `docs/reports/model_v2_catboost_tuning_report.md` | `docs/evidence/model-selection/catboost-tuning.md` |
| `docs/reports/model_v2_controlled_weight_search_report.md` | `docs/evidence/model-selection/controlled-weight-search.md` |
| `docs/reports/model_v2_cost_sensitive_policy_report.md` | `docs/evidence/model-selection/cost-sensitive-policy.md` |
| `docs/reports/model_v2_deep_learning_baseline_report.md` | `docs/evidence/model-selection/deep-learning-baseline.md` |
| `docs/reports/model_v2_false_negative_analysis_report.md` | `docs/evidence/model-selection/false-negative-analysis.md` |
| `docs/reports/model_v2_final_policy_validation_report.md` | `docs/evidence/model-selection/final-policy-validation.md` |
| `docs/reports/model_v2_fn_driven_feature_additions.md` | `docs/evidence/model-selection/false-negative-feature-additions.md` |
| `docs/reports/model_v2_model_family_comparison_report.md` | `docs/evidence/model-selection/model-family-comparison.md` |
| `docs/reports/model_v2_recall_improvement_report.md` | `docs/evidence/model-selection/recall-improvement.md` |
| `docs/reports/model_v2_threshold_selection_report.md` | `docs/evidence/model-selection/threshold-selection.md` |
| `docs/reports/repository_architecture_and_capability_audit.md` | `docs/evidence/architecture-audit.md` |
| `docs/roadmap/post-v1-ai-agent-integration.md` | `docs/roadmap/ai-agent-integration.md` |

## Test layout

| Path | Responsibility |
| --- | --- |
| `tests/unit/` | Isolated checks and default pytest discovery |
| `tests/integration/` | API, configuration, bundle and snapshot checks with synthetic inputs |
| `tests/model_integration/` | Owner-run checks that load trained bundles or fit models or preprocessors |
| `tests/ci-selection.txt` | Reviewed list of explicit test files run in CI |

The API contract module combines endpoint responses, controlled failures and
metrics checks using predictor stubs. Some test modules still live directly
under `tests/` pending classification and relocation.

## Proposed application moves

These paths are proposed for separate, approved batches. This table does not describe applied changes. Validate imports and relative paths per group. Verify installation and preserve artifact, API, and rollback contracts before accepting runtime moves.

| Existing path | Proposed path |
| --- | --- |
| `tests/test_data_pipeline.py` | `tests/data/test_data_pipeline.py` |
| `tests/test_catboost_tuning.py` | `tests/ml/test_catboost_tuning.py` |
| `tests/test_catboost_tuning_report.py` | `tests/reports/test_catboost_tuning_report.py` |
| `tests/test_controlled_weight_search.py` | `tests/ml/test_controlled_weight_search.py` |
| `tests/test_controlled_weight_search_report.py` | `tests/reports/test_controlled_weight_search_report.py` |
| `tests/test_cost_sensitive_policy.py` | `tests/ml/test_cost_sensitive_policy.py` |
| `tests/test_cost_sensitive_policy_report.py` | `tests/reports/test_cost_sensitive_policy_report.py` |
| `tests/test_data_flow_smoke_check.py` | `tests/data/test_data_flow_smoke_check.py` |
| `tests/test_deep_learning_baseline.py` | `tests/ml/test_deep_learning_baseline.py` |
| `tests/test_deep_learning_baseline_report.py` | `tests/reports/test_deep_learning_baseline_report.py` |
| `tests/test_false_negative_analysis.py` | `tests/ml/test_false_negative_analysis.py` |
| `tests/test_false_negative_analysis_report.py` | `tests/reports/test_false_negative_analysis_report.py` |
| `tests/test_final_policy_validation.py` | `tests/ml/test_final_policy_validation.py` |
| `tests/test_final_policy_validation_report.py` | `tests/reports/test_final_policy_validation_report.py` |
| `tests/test_model_family_comparison.py` | `tests/ml/test_model_family_comparison.py` |
| `tests/test_model_family_comparison_report.py` | `tests/reports/test_model_family_comparison_report.py` |
| `tests/test_recall_improvement.py` | `tests/ml/test_recall_improvement.py` |
| `tests/test_recall_improvement_report.py` | `tests/reports/test_recall_improvement_report.py` |
| `tests/test_threshold_selection_report.py` | `tests/reports/test_threshold_selection_report.py` |
| `tests/test_train_lgbm_candidate.py` | `tests/ml/test_train_lgbm_candidate.py` |
