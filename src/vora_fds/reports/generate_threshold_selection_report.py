from __future__ import annotations

from pathlib import Path
from typing import Any

from vora_fds.paths import workspace_root

PROJECT_ROOT = workspace_root()

from vora_fds.training.catboost_training import run_lightgbm_experiment

DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "docs" / "evidence" / "model-selection" / "threshold-selection.md"
)
REPORT_COLUMNS = [
    "threshold",
    "precision",
    "recall",
    "f1_score",
    "alert_rate",
    "false_positives",
    "false_negatives",
    "true_positives",
    "true_negatives",
]


def generate_threshold_selection_report(
    *,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """
    Generate a threshold selection report without writing artifacts.

    The training pipeline is called with ``write_artifacts=False`` so the report
    uses in-memory validation and test probabilities and leaves model bundles untouched.
    """

    summary = run_lightgbm_experiment(write_artifacts=False)
    report = build_threshold_selection_markdown(summary)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return {
        "output_path": str(output_path),
        "recommended_threshold": summary["threshold_selection"][
            "recommended_threshold"
        ],
        "artifacts_written": summary["artifacts_written"],
        "would_write_artifacts": summary["would_write_artifacts"],
    }


def build_threshold_selection_markdown(summary: dict[str, Any]) -> str:
    threshold_selection = summary["threshold_selection"]
    recommended = threshold_selection["recommended_metrics"]

    return "\n".join(
        [
            "# Threshold Selection Report",
            "",
            "## Purpose",
            "",
            (
                "This report evaluates candidate operating thresholds before "
                "artifact promotion or API integration. It does not modify `/predict`, "
                "legacy LightGBM artifacts, candidate artifacts, or production threshold files."
            ),
            "",
            "## Context",
            "",
            f"- Model type: {summary['model_type']}",
            f"- Feature engineering version: {summary['feature_engineering_version']}",
            f"- Feature count: {summary['feature_count']}",
            f"- Artifact writing requested: {summary['would_write_artifacts']}",
            f"- Artifacts written: {summary['artifacts_written']}",
            "",
            "## Recommended Operating Threshold",
            "",
            f"- Recommended threshold: {threshold_selection['recommended_threshold']:.2f}",
            f"- Selection rule: {threshold_selection['selection_rule']}",
            f"- Minimum recall target: {threshold_selection['min_recall']:.2f}",
            f"- Maximum alert-rate target: {threshold_selection['max_alert_rate']:.2f}",
            f"- Precision: {recommended['precision']:.4f}",
            f"- Recall: {recommended['recall']:.4f}",
            f"- F1-score: {recommended['f1_score']:.4f}",
            f"- Alert rate: {recommended['alert_rate']:.4f}",
            "",
            "## Validation Threshold Comparison",
            "",
            _markdown_table(summary["validation_threshold_comparison"]),
            "",
            "## Test Threshold Comparison",
            "",
            _markdown_table(summary["test_threshold_comparison"]),
            "",
            "## Interpretation",
            "",
            (
                "The recommended threshold is selected from validation predictions. "
                "The test table is included as a holdout sanity check. A threshold "
                "should only be promoted if the validation and test tradeoff between "
                "fraud capture, precision, false positives, and alert rate is acceptable "
                "for the intended review capacity."
            ),
            "",
            "## Safety Notes",
            "",
            "- `/predict` remains on LightGBM.",
            "- legacy LightGBM artifacts are not modified.",
            "- candidate artifacts are not written by this workflow.",
            "- `write_artifacts=False` remains the default.",
            "",
        ]
    )


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(REPORT_COLUMNS) + " |"
    separator = "| " + " | ".join(["---"] * len(REPORT_COLUMNS)) + " |"
    body = [
        "| "
        + " | ".join(_format_table_value(row[column]) for column in REPORT_COLUMNS)
        + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _format_table_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    result = generate_threshold_selection_report()
    print(
        "threshold selection report written to "
        f"{result['output_path']} with recommended threshold "
        f"{result['recommended_threshold']:.2f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
