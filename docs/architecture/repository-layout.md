# Repository layout and migration map

Target release: Vora Fraud Detection System v1.0.0. See the [MVP release plan](../planning/mvp-plan.md) for scope and acceptance.

Use descriptive names for maintained folders and files. Markdown documents use lowercase kebab-case, and Python modules use lowercase snake_case. Release versions belong in document metadata, release records, and explicit compatibility contracts. Historical evidence retains the names, model identifiers, and commands that applied when it was collected.

## Directory responsibilities

| Path | Responsibility |
| --- | --- |
| `api/` and `ml/` | Stable runtime import roots for FastAPI, inference, and ML workflows |
| `configs/` and `monitoring/` | Configuration and telemetry |
| `lakehouse/`, `model_artifacts/`, `artifacts/` | Data pipeline paths, versioned model bundle contracts, and runtime or run evidence |
| `scripts/` | Data, model bundle and report entry points |
| `tests/` | Regression, benchmark and evaluation checks |
| `docs/architecture/`, `docs/interfaces/`, `docs/operations/`, `docs/planning/`, `docs/evidence/`, and `docs/roadmap/` | System design, published interface shape, operating guides, forward plan, prior results, and future work |
| `docs/references.md` | Authoritative sources and their use in engineering decisions |

## Proposed application folder changes

Group CLI commands into data, model and report subdirectories and group tests by component. Review container definitions for consolidation under a deployment directory. Rename internal experiment modules and dashboard and config filenames by purpose. Apply those moves as separate, validated steps after recording the existing baseline and before API feature work. Keep test folders grouped by responsibility and select lightweight unit checks separately from checks that need model artifacts. Preserve existing data, artifact, and Terraform boundaries. Verify installed imports, saved model resolution, entry-point paths, Compose and CI together before accepting the application migration.

## Compatibility boundaries

- `POST /predict`, `POST /predict/v2`, metric labels, and the versioned model bundle manifest and artifact filenames continue to identify the existing interfaces and artifacts. The application release version is independent from the model identifiers. The replacement major HTTP contract and approved legacy route retirement are documented in the [API migration plan](../planning/api-migration.md).
- The saved feature transformer can reference `ml.training.feature_engineering_v2.FeatureEngineeringV2`. Keep its import path until persisted artifact compatibility is independently verified and a migration is accepted.
- Evidence and runtime model files keep their existing identities. The documentation move does not convert historical evaluations into v1.0.0 acceptance evidence.
- The Docker build still uses the repository root as context. The current Dockerfile paths are `api/Dockerfile` and `api/streaming/Dockerfile`. The development dependency source remains `requirements.txt` until the planned packaging migration is verified.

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

## Proposed application moves

These paths are proposed for separate, approved batches. This table does not describe applied changes. Validate imports and relative paths per group. Verify installation and preserve artifact, API, and rollback contracts before accepting runtime moves.

| Existing path | Proposed path |
| --- | --- |
| `api/Dockerfile` | `deploy/docker/api.Dockerfile` |
| `api/streaming/Dockerfile` | `deploy/docker/streaming.Dockerfile` |
| `configs/feature_engineering_v2.yaml` | `configs/catboost_features.yaml` |
| `ml/experiments/model_v2_catboost_tuning.py` | `ml/experiments/catboost_tuning.py` |
| `ml/experiments/model_v2_controlled_weight_search.py` | `ml/experiments/controlled_weight_search.py` |
| `ml/experiments/model_v2_cost_sensitive_policy.py` | `ml/experiments/cost_sensitive_policy.py` |
| `ml/experiments/model_v2_deep_learning_baseline.py` | `ml/experiments/deep_learning_baseline.py` |
| `ml/experiments/model_v2_false_negative_analysis.py` | `ml/experiments/false_negative_analysis.py` |
| `ml/experiments/model_v2_final_policy_validation.py` | `ml/experiments/final_policy_validation.py` |
| `ml/experiments/model_v2_model_family_comparison.py` | `ml/experiments/model_family_comparison.py` |
| `ml/experiments/model_v2_recall_improvement.py` | `ml/experiments/recall_improvement.py` |
| `ml/inference/predict_v2.py` | `ml/inference/predict_catboost.py` |
| `ml/pipelines/training_pipeline_v2.py` | `ml/pipelines/train_catboost_pipeline.py` |
| `ml/training/train_lgbm_v2.py` | `ml/training/train_lgbm_candidate.py` |
| `ml/utils/threshold_evaluation_v2.py` | `ml/utils/threshold_evaluation.py` |
| `ml/utils/threshold_selection_v2.py` | `ml/utils/threshold_selection.py` |
| `monitoring/grafana/dashboards/model_v2_api_dashboard.json` | `monitoring/grafana/dashboards/fraud-inference.json` |
| `notebooks/03_model_v2_data_quality_audit.ipynb` | `notebooks/03_data_quality_audit.ipynb` |
| `scripts/build_curated_dataset.py` | `scripts/data/build_curated_dataset.py` |
| `scripts/create_model_v2_catboost_artifacts.py` | `scripts/model/create_catboost_bundle.py` |
| `scripts/generate_model_v2_catboost_tuning_report.py` | `scripts/reports/generate_catboost_tuning_report.py` |
| `scripts/generate_model_v2_controlled_weight_search_report.py` | `scripts/reports/generate_controlled_weight_search_report.py` |
| `scripts/generate_model_v2_cost_sensitive_policy_report.py` | `scripts/reports/generate_cost_sensitive_policy_report.py` |
| `scripts/generate_model_v2_deep_learning_baseline_report.py` | `scripts/reports/generate_deep_learning_baseline_report.py` |
| `scripts/generate_model_v2_false_negative_analysis_report.py` | `scripts/reports/generate_false_negative_analysis_report.py` |
| `scripts/generate_model_v2_final_policy_validation_report.py` | `scripts/reports/generate_final_policy_validation_report.py` |
| `scripts/generate_model_v2_model_family_comparison_report.py` | `scripts/reports/generate_model_family_comparison_report.py` |
| `scripts/generate_model_v2_recall_improvement_report.py` | `scripts/reports/generate_recall_improvement_report.py` |
| `scripts/generate_model_v2_threshold_selection_report.py` | `scripts/reports/generate_threshold_selection_report.py` |
| `scripts/ingest_raw_to_parquet.py` | `scripts/data/ingest_raw_to_parquet.py` |
| `scripts/smoke_check_model_v2_data_flow.py` | `scripts/model/smoke_check_data_flow.py` |
| `scripts/validate_model_v2_catboost_artifacts.py` | `scripts/model/validate_catboost_bundle.py` |
| `tests/test_api.py` | `tests/api/test_api.py` |
| `tests/test_data_pipeline.py` | `tests/data/test_data_pipeline.py` |
| `tests/test_feature_contract_guards.py` | `tests/ml/test_feature_contract_guards.py` |
| `tests/test_feature_engineering_v2.py` | `tests/ml/test_catboost_features.py` |
| `tests/test_grafana_dashboard.py` | `tests/operations/test_grafana_dashboard.py` |
| `tests/test_inference.py` | `tests/ml/test_inference.py` |
| `tests/test_model_artifacts.py` | `tests/ml/test_model_artifacts.py` |
| `tests/test_model_v2_catboost_artifact_creation.py` | `tests/ml/test_catboost_artifact_creation.py` |
| `tests/test_model_v2_catboost_artifact_validation.py` | `tests/ml/test_catboost_artifact_validation.py` |
| `tests/test_model_v2_catboost_tuning.py` | `tests/ml/test_catboost_tuning.py` |
| `tests/test_model_v2_catboost_tuning_report.py` | `tests/reports/test_catboost_tuning_report.py` |
| `tests/test_model_v2_controlled_weight_search.py` | `tests/ml/test_controlled_weight_search.py` |
| `tests/test_model_v2_controlled_weight_search_report.py` | `tests/reports/test_controlled_weight_search_report.py` |
| `tests/test_model_v2_cost_sensitive_policy.py` | `tests/ml/test_cost_sensitive_policy.py` |
| `tests/test_model_v2_cost_sensitive_policy_report.py` | `tests/reports/test_cost_sensitive_policy_report.py` |
| `tests/test_model_v2_data_flow_smoke_check.py` | `tests/data/test_data_flow_smoke_check.py` |
| `tests/test_model_v2_deep_learning_baseline.py` | `tests/ml/test_deep_learning_baseline.py` |
| `tests/test_model_v2_deep_learning_baseline_report.py` | `tests/reports/test_deep_learning_baseline_report.py` |
| `tests/test_model_v2_false_negative_analysis.py` | `tests/ml/test_false_negative_analysis.py` |
| `tests/test_model_v2_false_negative_analysis_report.py` | `tests/reports/test_false_negative_analysis_report.py` |
| `tests/test_model_v2_final_policy_validation.py` | `tests/ml/test_final_policy_validation.py` |
| `tests/test_model_v2_final_policy_validation_report.py` | `tests/reports/test_final_policy_validation_report.py` |
| `tests/test_model_v2_model_family_comparison.py` | `tests/ml/test_model_family_comparison.py` |
| `tests/test_model_v2_model_family_comparison_report.py` | `tests/reports/test_model_family_comparison_report.py` |
| `tests/test_model_v2_recall_improvement.py` | `tests/ml/test_recall_improvement.py` |
| `tests/test_model_v2_recall_improvement_report.py` | `tests/reports/test_recall_improvement_report.py` |
| `tests/test_model_v2_threshold_selection_report.py` | `tests/reports/test_threshold_selection_report.py` |
| `tests/test_predict_v2.py` | `tests/ml/test_predict_catboost.py` |
| `tests/test_threshold_evaluation_v2.py` | `tests/ml/test_threshold_evaluation.py` |
| `tests/test_threshold_selection_v2.py` | `tests/ml/test_threshold_selection.py` |
| `tests/test_train_lgbm_v2.py` | `tests/ml/test_train_lgbm_candidate.py` |
| `tests/test_training.py` | `tests/ml/test_training.py` |
| `tests/test_training_pipeline_v2.py` | `tests/ml/test_train_catboost_pipeline.py` |
