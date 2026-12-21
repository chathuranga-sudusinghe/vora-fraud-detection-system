import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest

from vora_fds.data import run_batch_prediction, transform_test_batch
from vora_fds.serving.inference_pipeline import load_artifacts
from vora_fds.serving.model_bundles import (
    LEGACY_LIGHTGBM_BUNDLE_FILES,
    LIGHTGBM_BUNDLE_FILES,
    lightgbm_bundle_paths,
)
from vora_fds.serving.predict_catboost import CatBoostPredictor
from vora_fds.serving.predict_lightgbm import FraudPredictor
from vora_fds.serving.streaming.inference_pipeline import StreamingFraudScorer


@pytest.fixture
def configured_bundle_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "model_artifacts"
    legacy.mkdir()
    for name in LEGACY_LIGHTGBM_BUNDLE_FILES.values():
        (legacy / name).touch()
    lightgbm = tmp_path / "artifacts/models/lightgbm"
    lightgbm.mkdir(parents=True)
    monkeypatch.setenv("FDS_MODEL_ROOT", str(lightgbm.parent))
    return lightgbm


def test_unset_model_root_uses_default_bundle_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("FDS_MODEL_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    assert lightgbm_bundle_paths()["model"] == Path(
        "model_artifacts/fraud_lgbm_v1.joblib"
    )
    assert CatBoostPredictor().artifact_dir == Path("artifacts/models/catboost")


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
    model = SimpleNamespace(
        booster_=SimpleNamespace(feature_name=lambda: ["amount"]),
        predict_proba=lambda _: np.array([[0.25, 0.75]]),
    )
    transformer = SimpleNamespace(transform=lambda data: data)
    loaded = []
    outputs = []

    def load_stub(source):
        path = (source if isinstance(source, Path) else Path(source.name)).resolve()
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


@pytest.fixture(params=["legacy", "configured"])
def batch_bundle(request, monkeypatch, tmp_path):
    monkeypatch.setattr(run_batch_prediction, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_batch_prediction, "CURATED_DIR", tmp_path / "curated")
    if request.param == "configured":
        monkeypatch.setenv("FDS_MODEL_ROOT", str(tmp_path / "models"))
        directory = tmp_path / "models" / "lightgbm"
        filenames = LIGHTGBM_BUNDLE_FILES
        version = "lightgbm-candidate"
    else:
        monkeypatch.delenv("FDS_MODEL_ROOT", raising=False)
        directory = tmp_path / "model_artifacts"
        filenames = LEGACY_LIGHTGBM_BUNDLE_FILES
        version = "v1"

    directory.mkdir(parents=True)
    paths = {key: directory / name for key, name in filenames.items()}
    for path in paths.values():
        path.touch()
    model_bytes = b"synthetic model file used by a load stub"
    paths["model"].write_bytes(model_bytes)
    paths["feature_columns"].write_text(
        json.dumps(["amount", "hour"]), encoding="utf-8"
    )
    if "metadata" in paths:
        paths["metadata"].write_text(
            json.dumps({"model_version": version}), encoding="utf-8"
        )
    return paths, version, model_bytes


def test_batch_manifest_identifies_the_loaded_model(batch_bundle, monkeypatch):
    paths, version, model_bytes = batch_bundle
    frame = pd.DataFrame({"amount": [20.0], "hour": [4]})
    predictions = []
    manifests = []

    def load_stub(source):
        model_path = Path(source.name)
        assert model_path == paths["model"]
        model_path.rename(model_path.with_suffix(".original"))
        model_path.write_bytes(b"replacement model bytes")
        assert source.read() == model_bytes
        return SimpleNamespace(
            booster_=SimpleNamespace(feature_name=lambda: ["amount", "hour"]),
            predict_proba=lambda data: np.array([[0.25, 0.75]]),
        )

    monkeypatch.setattr(joblib, "load", load_stub)
    monkeypatch.setattr(pd, "read_parquet", lambda path: frame)
    monkeypatch.setattr(
        pd.DataFrame,
        "to_parquet",
        lambda self, path, **kwargs: predictions.append(self),
    )
    monkeypatch.setattr(
        run_batch_prediction,
        "write_manifest",
        lambda manifest, directory: manifests.append((manifest, directory)),
    )

    run_id = run_batch_prediction.run_with_manifest()

    assert len(predictions) == 1
    assert predictions[0]["fraud_probability"].tolist() == [0.75]
    [(manifest, directory)] = manifests
    assert (
        directory == run_batch_prediction.PROJECT_ROOT / "artifacts" / "runs" / run_id
    )
    assert manifest.outputs["model_path"] == str(paths["model"])
    assert manifest.outputs["model_version"] == version
    assert manifest.outputs["model_sha256"] == sha256(model_bytes).hexdigest()


@pytest.mark.parametrize("batch_bundle", ["configured"], indirect=True)
def test_batch_rejects_missing_configured_model_version(batch_bundle, monkeypatch):
    paths, _, _ = batch_bundle
    paths["metadata"].write_text("{}", encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail(
            "Missing model version must stop the batch before data or model I/O."
        )

    monkeypatch.setattr(pd, "read_parquet", unexpected)
    monkeypatch.setattr(joblib, "load", unexpected)
    with pytest.raises(ValueError, match="metadata must identify the model version"):
        run_batch_prediction.run_with_manifest()


@pytest.mark.parametrize(
    ("columns", "bundle_columns", "booster_columns", "error"),
    [
        (
            ["hour", "amount"],
            ["amount", "hour"],
            ["amount", "hour"],
            "Curated batch columns",
        ),
        (["amount"], ["amount", "hour"], ["amount", "hour"], "Curated batch columns"),
        (
            ["amount", "hour", "extra"],
            ["amount", "hour"],
            ["amount", "hour"],
            "Curated batch columns",
        ),
        (
            ["amount", "amount"],
            ["amount", "hour"],
            ["amount", "hour"],
            "Curated batch columns",
        ),
        (["amount", "hour"], ["amount", "amount"], ["amount", "hour"], "unique names"),
        (["amount", "hour"], ["amount", 1], ["amount", "hour"], "unique names"),
        (
            ["amount", "hour"],
            ["amount", "hour"],
            ["hour", "amount"],
            "booster feature names",
        ),
    ],
)
def test_batch_rejects_invalid_feature_order_before_prediction_or_writes(
    columns, bundle_columns, booster_columns, error, batch_bundle, monkeypatch
):
    paths, _, _ = batch_bundle
    paths["feature_columns"].write_text(json.dumps(bundle_columns), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("An invalid batch must not predict or write output.")

    monkeypatch.setattr(pd, "read_parquet", lambda path: pd.DataFrame(columns=columns))
    monkeypatch.setattr(
        joblib,
        "load",
        lambda source: SimpleNamespace(
            booster_=SimpleNamespace(feature_name=lambda: booster_columns),
            predict_proba=unexpected,
        ),
    )
    monkeypatch.setattr(pd.DataFrame, "to_parquet", unexpected)
    monkeypatch.setattr(run_batch_prediction, "write_manifest", unexpected)

    with pytest.raises(ValueError, match=error):
        run_batch_prediction.run_with_manifest()
