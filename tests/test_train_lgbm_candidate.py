import numpy as np
import pandas as pd
import pytest

import fraud_detection.training.train_lightgbm_candidate as lightgbm_candidate_module
from fraud_detection.training.train_lightgbm_candidate import fit_lightgbm_candidate


def test_fit_lightgbm_candidate_default_does_not_set_scale_pos_weight(monkeypatch):
    created_params = []

    monkeypatch.setattr(
        lightgbm_candidate_module,
        "LGBMClassifier",
        _fake_lgbm_classifier(created_params),
    )

    fit_lightgbm_candidate(
        X_train=pd.DataFrame({"feature": [1.0, 2.0]}),
        y_train=pd.Series([0, 1]),
        X_val=pd.DataFrame({"feature": [3.0, 4.0]}),
        y_val=pd.Series([0, 1]),
        categorical_cols=[],
    )

    assert "scale_pos_weight" not in created_params[0]


def test_fit_lightgbm_candidate_sets_scale_pos_weight_when_explicit(monkeypatch):
    created_params = []

    monkeypatch.setattr(
        lightgbm_candidate_module,
        "LGBMClassifier",
        _fake_lgbm_classifier(created_params),
    )

    fit_lightgbm_candidate(
        X_train=pd.DataFrame({"feature": [1.0, 2.0]}),
        y_train=pd.Series([0, 1]),
        X_val=pd.DataFrame({"feature": [3.0, 4.0]}),
        y_val=pd.Series([0, 1]),
        categorical_cols=[],
        scale_pos_weight=3.5,
    )

    assert created_params[0]["scale_pos_weight"] == 3.5


def test_fit_lightgbm_candidate_allows_empty_categorical_columns(monkeypatch):
    created_params = []

    monkeypatch.setattr(
        lightgbm_candidate_module,
        "LGBMClassifier",
        _fake_lgbm_classifier(created_params),
    )

    model, probabilities = fit_lightgbm_candidate(
        X_train=pd.DataFrame({"feature": [1.0, 2.0]}),
        y_train=pd.Series([0, 1]),
        X_val=pd.DataFrame({"feature": [3.0, 4.0]}),
        y_val=pd.Series([0, 1]),
        categorical_cols=[],
    )

    assert model.fit_called is True
    assert probabilities.tolist() == [0.2, 0.8]


def test_fit_lightgbm_candidate_rejects_missing_categorical_columns(monkeypatch):
    created_params = []

    monkeypatch.setattr(
        lightgbm_candidate_module,
        "LGBMClassifier",
        _fake_lgbm_classifier(created_params),
    )

    with pytest.raises(ValueError, match="Categorical columns missing"):
        fit_lightgbm_candidate(
            X_train=pd.DataFrame({"feature": [1.0, 2.0]}),
            y_train=pd.Series([0, 1]),
            X_val=pd.DataFrame({"feature": [3.0, 4.0]}),
            y_val=pd.Series([0, 1]),
            categorical_cols=["missing_category"],
        )


def _fake_lgbm_classifier(created_params):
    class FakeLGBMClassifier:
        def __init__(self, **params):
            created_params.append(params)
            self.best_iteration_ = 1
            self.best_score_ = {"valid_0": {"auc": 0.5}}
            self.fit_called = False

        def fit(self, *args, **kwargs):
            self.fit_called = True
            return self

        def predict_proba(self, X):
            return np.array([[0.8, 0.2], [0.2, 0.8]])[: len(X)]

    return FakeLGBMClassifier
