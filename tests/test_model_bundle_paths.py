import json
from pathlib import Path
from types import SimpleNamespace

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import run_batch_prediction, transform_test_batch
from fraud_detection.serving.inference_pipeline import load_artifacts
from fraud_detection.serving.model_bundles import (
    LEGACY_CATBOOST_BUNDLE_FILES,
    LEGACY_LIGHTGBM_BUNDLE_FILES,
    LIGHTGBM_BUNDLE_FILES,
    lightgbm_bundle_paths,
)
from fraud_detection.serving.predict_catboost import CatBoostPredictor
from fraud_detection.serving.predict_lightgbm import FraudPredictor
from fraud_detection.serving.streaming.inference_pipeline import StreamingFraudScorer


@pytest.fixture
def configured_bundle_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "model_artifacts"
    legacy.mkdir()
    for name in (
        *LEGACY_LIGHTGBM_BUNDLE_FILES.values(),
        *LEGACY_CATBOOST_BUNDLE_FILES.values(),
    ):
        (legacy / name).touch()
    lightgbm = tmp_path / "artifacts/models/lightgbm"
    lightgbm.mkdir(parents=True)
    monkeypatch.setenv("FDS_MODEL_ROOT", str(lightgbm.parent))
    return lightgbm


def test_unset_model_root_keeps_legacy_bundle_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("FDS_MODEL_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    assert lightgbm_bundle_paths()["model"] == Path(
        "model_artifacts/fraud_lgbm_v1.joblib"
    )
    assert CatBoostPredictor().artifact_dir == Path("model_artifacts")


def test_configured_model_root_selects_both_canonical_bundle_paths(
    configured_bundle_root, tmp_path
):
    for name in LIGHTGBM_BUNDLE_FILES.values():
        (configured_bundle_root / name).touch()
    lightgbm_paths = lightgbm_bundle_paths(tmp_path)
    assert (
        lightgbm_paths["model"] == tmp_path / "artifacts/models/lightgbm/model.joblib"
    )
    assert (
        lightgbm_paths["transformer"]
        == tmp_path / "artifacts/models/lightgbm/feature_transformer.joblib"
    )

    predictor = CatBoostPredictor()
    assert predictor.artifact_dir == configured_bundle_root.parent / "catboost"
    with pytest.raises(
        FileNotFoundError, match=r"artifacts/models/catboost/model\.joblib"
    ):
        predictor._ensure_loaded()


@pytest.mark.parametrize(
    "caller",
    (
        FraudPredictor,
        StreamingFraudScorer,
        load_artifacts,
        transform_test_batch.main,
        run_batch_prediction.main,
    ),
)
def test_partial_configured_bundle_fails_before_loading_models_or_data(
    caller, configured_bundle_root, monkeypatch
):
    for key in ("model", "transformer"):
        (configured_bundle_root / LIGHTGBM_BUNDLE_FILES[key]).touch()

    def unexpected_io(*args, **kwargs):
        pytest.fail("Model or data I/O occurred before bundle validation")

    monkeypatch.setattr(joblib, "load", unexpected_io)
    monkeypatch.setattr(pd, "read_parquet", unexpected_io)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", unexpected_io)

    with pytest.raises(
        FileNotFoundError,
        match=r"feature_columns\.json, metadata\.json, threshold\.json",
    ):
        caller()


def test_complete_bundle_is_shared_by_serving_and_batch_callers(
    configured_bundle_root, monkeypatch, tmp_path
):
    bundle = configured_bundle_root
    for name in LIGHTGBM_BUNDLE_FILES.values():
        (bundle / name).touch()
    (bundle / "feature_columns.json").write_text(
        json.dumps(["amount"]), encoding="utf-8"
    )
    (bundle / "metadata.json").write_text(
        json.dumps({"model_version": "lightgbm-candidate"}), encoding="utf-8"
    )
    (bundle / "threshold.json").write_text(
        json.dumps({"threshold": 0.5}), encoding="utf-8"
    )

    frame = pd.DataFrame({"amount": [20.0]})
    model = SimpleNamespace(predict_proba=lambda _: np.array([[0.25, 0.75]]))
    transformer = SimpleNamespace(transform=lambda data: data)
    loaded = []
    outputs = []

    def load_stub(path):
        path = path.resolve()
        assert path.parent == bundle
        loaded.append(path.name)
        return {"model.joblib": model, "feature_transformer.joblib": transformer}[
            path.name
        ]

    monkeypatch.setattr(joblib, "load", load_stub)
    monkeypatch.setattr(pd, "read_parquet", lambda _: frame)
    monkeypatch.setattr(
        pd.DataFrame, "to_parquet", lambda self, path, **_: outputs.append(path)
    )
    monkeypatch.setattr(transform_test_batch, "CURATED_DIR", tmp_path)
    monkeypatch.setattr(run_batch_prediction, "CURATED_DIR", tmp_path)

    predictor = FraudPredictor()
    assert predictor.model_version == "lightgbm-candidate"
    assert predictor.predict(frame)["fraud_probability"].tolist() == [0.75]
    assert StreamingFraudScorer().score_transaction({"amount": 20.0}) == 0.75
    assert load_artifacts() == (model, transformer, 0.5)
    transform_test_batch.main()
    assert run_batch_prediction.main() == bundle / "model.joblib"
    assert loaded.count("model.joblib") == 4
    assert loaded.count("feature_transformer.joblib") == 4
    assert outputs == [
        tmp_path / "test_batch_curated.parquet",
        tmp_path / "test_batch_predictions.parquet",
    ]
