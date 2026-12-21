from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vora_fds.evaluation.threshold_evaluation import evaluate_candidate_thresholds
from vora_fds.evaluation.threshold_selection import select_candidate_operating_threshold
from vora_fds.features.catboost_features import CatBoostFeatureTransformer
from vora_fds.training.catboost_training import (
    DEFAULT_IDENTITY_PATH,
    DEFAULT_TRANSACTION_PATH,
    align_categorical_features_for_lightgbm,
    evaluate_candidate_predictions,
    load_transaction_identity_dataset,
    prepare_time_based_train_val_test_split,
    validate_feature_columns_match,
)
from vora_fds.training.train_lightgbm_candidate import fit_lightgbm_candidate

FALSE_NEGATIVE_ANALYSIS_THRESHOLDS: tuple[float, ...] = (0.10, 0.20)


def calculate_scale_pos_weight(y_train: pd.Series) -> float:
    """Calculate LightGBM scale_pos_weight as non-fraud count / fraud count."""

    fraud_count = int((y_train == 1).sum())
    non_fraud_count = int((y_train == 0).sum())
    if fraud_count == 0:
        raise ValueError("Cannot calculate scale_pos_weight with zero fraud rows.")
    if non_fraud_count == 0:
        raise ValueError("Cannot calculate scale_pos_weight with zero non-fraud rows.")

    return float(non_fraud_count / fraud_count)


def summarize_false_negatives(
    y_true: pd.Series,
    y_proba: Any,
    *,
    thresholds: tuple[float, ...] = FALSE_NEGATIVE_ANALYSIS_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Summarize missed fraud cases at recall-focused thresholds."""

    y_true_array = np.asarray(y_true)
    y_proba_array = np.asarray(y_proba)
    fraud_count = int((y_true_array == 1).sum())

    rows = []
    for threshold in thresholds:
        predicted_positive = y_proba_array >= threshold
        false_negatives = int(np.sum((y_true_array == 1) & ~predicted_positive))
        rows.append(
            {
                "threshold": float(threshold),
                "false_negatives": false_negatives,
                "fraud_count": fraud_count,
                "missed_fraud_rate": _safe_divide(false_negatives, fraud_count),
            }
        )

    return rows


def run_recall_improvement_experiment(
    *,
    transaction_path=DEFAULT_TRANSACTION_PATH,
    identity_path=DEFAULT_IDENTITY_PATH,
) -> dict[str, Any]:
    """
    Compare the LightGBM baseline with a candidate using scale_pos_weight.

    This experiment is non-mutating. It trains candidates in memory and does not
    write model artifacts, threshold files, or production inference changes.
    """

    merged = load_transaction_identity_dataset(
        transaction_path=transaction_path,
        identity_path=identity_path,
    )
    splits = prepare_time_based_train_val_test_split(merged)

    transformer = CatBoostFeatureTransformer()
    X_train_transformed = transformer.fit_transform(splits["X_train"])
    X_val_transformed = transformer.transform(splits["X_val"])
    X_test_transformed = transformer.transform(splits["X_test"])
    validate_feature_columns_match(
        X_train_transformed, X_val_transformed, X_test_transformed
    )

    categorical_cols = [
        col
        for col in transformer.categorical_columns_
        if col in X_train_transformed.columns
    ]
    X_train_transformed, X_val_transformed, X_test_transformed = (
        align_categorical_features_for_lightgbm(
            X_train=X_train_transformed,
            X_val=X_val_transformed,
            X_test=X_test_transformed,
            categorical_cols=categorical_cols,
        )
    )

    scale_pos_weight = calculate_scale_pos_weight(splits["y_train"])
    baseline = _train_and_evaluate_candidate(
        candidate_name="lightgbm_baseline",
        X_train=X_train_transformed,
        y_train=splits["y_train"],
        X_val=X_val_transformed,
        y_val=splits["y_val"],
        X_test=X_test_transformed,
        y_test=splits["y_test"],
        categorical_cols=categorical_cols,
        scale_pos_weight=None,
    )
    weighted = _train_and_evaluate_candidate(
        candidate_name="lightgbm_scale_pos_weight",
        X_train=X_train_transformed,
        y_train=splits["y_train"],
        X_val=X_val_transformed,
        y_val=splits["y_val"],
        X_test=X_test_transformed,
        y_test=splits["y_test"],
        categorical_cols=categorical_cols,
        scale_pos_weight=scale_pos_weight,
    )

    return {
        "experiment": "lightgbm_recall_improvement",
        "write_artifacts": False,
        "artifacts_written": False,
        "feature_count": len(transformer.feature_names_),
        "scale_pos_weight": scale_pos_weight,
        "train_fraud_count": int((splits["y_train"] == 1).sum()),
        "train_non_fraud_count": int((splits["y_train"] == 0).sum()),
        "lightgbm_baseline": baseline,
        "weighted_lightgbm": weighted,
    }


def _train_and_evaluate_candidate(
    *,
    candidate_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    categorical_cols: list[str],
    scale_pos_weight: float | None,
) -> dict[str, Any]:
    model, val_proba = fit_lightgbm_candidate(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        categorical_cols=categorical_cols,
        scale_pos_weight=scale_pos_weight,
    )
    test_proba = model.predict_proba(X_test)[:, 1]
    threshold_selection = select_candidate_operating_threshold(
        y_true=y_val,
        y_proba=val_proba,
    )
    threshold = threshold_selection["recommended_threshold"]

    return {
        "candidate": candidate_name,
        "scale_pos_weight": scale_pos_weight,
        "selected_threshold": threshold,
        "threshold_selection": {
            key: value
            for key, value in threshold_selection.items()
            if key != "threshold_comparison"
        },
        "validation_metrics": evaluate_candidate_predictions(
            y_true=y_val,
            y_proba=val_proba,
            threshold=threshold,
        ),
        "test_metrics": evaluate_candidate_predictions(
            y_true=y_test,
            y_proba=test_proba,
            threshold=threshold,
        ),
        "validation_threshold_comparison": evaluate_candidate_thresholds(
            y_true=y_val,
            y_proba=val_proba,
        ).to_dict(orient="records"),
        "test_threshold_comparison": evaluate_candidate_thresholds(
            y_true=y_test,
            y_proba=test_proba,
        ).to_dict(orient="records"),
        "validation_false_negative_analysis": summarize_false_negatives(
            y_true=y_val,
            y_proba=val_proba,
        ),
        "test_false_negative_analysis": summarize_false_negatives(
            y_true=y_test,
            y_proba=test_proba,
        ),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)
