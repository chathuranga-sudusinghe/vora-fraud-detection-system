import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from importlib.util import find_spec, module_from_spec
from types import ModuleType
from typing import Protocol, Self

import prometheus_client
import pytest
from fastapi.testclient import TestClient

from vora_fds.serving.model_bundles import CatBoostBundleUnavailable

TEST_MODEL_VERSION = "catboost-v0.5.0-20261216T140000Z-0123abcd"


class PredictionFrame(Protocol):
    def assign(self, **columns: object) -> Self: ...


class LightGBMStub:
    def predict(self, frame: PredictionFrame) -> PredictionFrame:
        return frame.assign(fraud_probability=0.25, fraud_prediction=1)


class CatBoostStub:
    def predict(self, frame: PredictionFrame) -> PredictionFrame:
        return frame.assign(
            fraud_probability=0.25,
            fraud_prediction=1,
            threshold=0.10,
            model_version=TEST_MODEL_VERSION,
            model_family="catboost",
            feature_count=831,
        )


class UnavailableLightGBM:
    def __init__(self) -> None:
        pytest.fail("CatBoost-only startup must not construct a LightGBM predictor.")


class FailingLightGBMPredictor(LightGBMStub):
    def predict(self, frame: PredictionFrame) -> PredictionFrame:
        raise RuntimeError("simulated LightGBM failure")


class FailingCatBoostPredictor(CatBoostStub):
    def predict(self, frame: PredictionFrame) -> PredictionFrame:
        raise RuntimeError("simulated CatBoost failure")


class MissingCatBoostPredictor(CatBoostStub):
    def predict(self, frame: PredictionFrame) -> PredictionFrame:
        raise CatBoostBundleUnavailable(
            "Missing model.joblib under the local bundle root"
        )


@contextmanager
def serving_client(
    scoring_mode: str | None,
    *,
    lightgbm_predictor: type[LightGBMStub] = LightGBMStub,
    catboost_predictor: type[CatBoostStub] = CatBoostStub,
    log_metric: Callable[[dict[str, object]], None] | None = None,
) -> Iterator[TestClient]:
    with pytest.MonkeyPatch.context() as patch:
        if scoring_mode is None:
            patch.delenv("FDS_SCORING_MODE", raising=False)
        else:
            patch.setenv("FDS_SCORING_MODE", scoring_mode)
        for module_name, class_name, predictor in (
            (
                "vora_fds.serving.predict_lightgbm",
                "FraudPredictor",
                UnavailableLightGBM
                if scoring_mode == "catboost-only"
                else lightgbm_predictor,
            ),
            (
                "vora_fds.serving.predict_catboost",
                "CatBoostPredictor",
                catboost_predictor,
            ),
        ):
            stub_module = ModuleType(module_name)
            setattr(stub_module, class_name, predictor)
            patch.setitem(sys.modules, module_name, stub_module)

        registry = prometheus_client.CollectorRegistry()
        for name in ("Counter", "Histogram", "make_asgi_app"):
            factory = getattr(prometheus_client, name)
            patch.setattr(prometheus_client, name, partial(factory, registry=registry))

        spec = find_spec("vora_fds.serving.main")
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)

        patch.setattr(module, "log_api_metric", log_metric or (lambda _event: None))
        with TestClient(module.app) as test_client:
            yield test_client


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with serving_client(None) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_lightgbm_response_contract(client: TestClient) -> None:
    response = client.post("/predict", json={"data": {"TransactionAmt": 20.0}})

    assert response.status_code == 200
    assert response.json() == {"fraud_probability": 0.25, "fraud_prediction": 1}


def test_catboost_response_contract(client: TestClient) -> None:
    response = client.post("/predict/catboost", json={"data": {"TransactionAmt": 20.0}})

    assert response.status_code == 200
    assert response.json() == {
        "fraud_probability": 0.25,
        "fraud_prediction": 1,
        "threshold": 0.10,
        "model_version": TEST_MODEL_VERSION,
        "model_family": "catboost",
        "feature_count": 831,
    }


def test_lightgbm_prediction_logs_success() -> None:
    events: list[dict[str, object]] = []
    with serving_client("dual", log_metric=events.append) as client:
        response = client.post("/predict", json={"data": {"TransactionAmt": 20.0}})

    assert response.status_code == 200
    assert events == [
        {
            "endpoint": "/predict",
            "model_version": "v1",
            "model_family": "lightgbm",
            "status": "success",
            "fraud_probability": 0.25,
            "fraud_prediction": 1,
        }
    ]


def test_lightgbm_prediction_logs_controlled_error() -> None:
    events: list[dict[str, object]] = []
    with serving_client(
        "dual", lightgbm_predictor=FailingLightGBMPredictor, log_metric=events.append
    ) as client:
        response = client.post("/predict", json={"data": {"TransactionAmt": 20.0}})

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction error"}
    assert events == [
        {
            "endpoint": "/predict",
            "model_version": "v1",
            "model_family": "lightgbm",
            "status": "error",
        }
    ]


def test_catboost_prediction_logs_success() -> None:
    events: list[dict[str, object]] = []
    with serving_client("catboost-only", log_metric=events.append) as client:
        response = client.post(
            "/predict/catboost", json={"data": {"TransactionAmt": 20.0}}
        )

    assert response.status_code == 200
    assert events == [
        {
            "endpoint": "/predict/catboost",
            "model_version": TEST_MODEL_VERSION,
            "model_family": "catboost",
            "status": "success",
            "fraud_probability": 0.25,
            "fraud_prediction": 1,
            "threshold": 0.10,
            "feature_count": 831,
        }
    ]


def test_catboost_prediction_logs_controlled_error() -> None:
    events: list[dict[str, object]] = []
    with serving_client(
        "catboost-only",
        catboost_predictor=FailingCatBoostPredictor,
        log_metric=events.append,
    ) as client:
        response = client.post(
            "/predict/catboost", json={"data": {"TransactionAmt": 20.0}}
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "CatBoost prediction error"}
    assert events == [
        {
            "endpoint": "/predict/catboost",
            "model_version": "unknown",
            "model_family": "catboost",
            "status": "error",
        }
    ]


def test_catboost_only_starts_without_a_bundle_and_returns_503_on_prediction() -> None:
    events: list[dict[str, object]] = []
    with serving_client(
        "catboost-only",
        catboost_predictor=MissingCatBoostPredictor,
        log_metric=events.append,
    ) as client:
        assert client.get("/health").json() == {"status": "healthy"}
        assert client.get("/docs").status_code == 200
        payload = {"data": {"TransactionAmt": 20.0}}
        assert client.post("/predict", json=payload).status_code == 404
        response = client.post("/predict/catboost", json=payload)

    assert response.status_code == 503
    assert response.json() == {"detail": "CatBoost model bundle is not available"}
    assert events == [
        {
            "endpoint": "/predict/catboost",
            "model_version": "unknown",
            "model_family": "catboost",
            "status": "error",
        }
    ]


@pytest.mark.parametrize("endpoint", ["/predict", "/predict/catboost"])
@pytest.mark.parametrize("payload", [{}, {"data": []}])
def test_invalid_scoring_request(
    client: TestClient, endpoint: str, payload: dict[str, object]
) -> None:
    response = client.post(endpoint, json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "data"]


def test_catboost_only_has_one_scoring_route_and_keeps_health_and_metrics() -> None:
    with serving_client("catboost-only") as test_client:
        assert test_client.get("/health").json() == {"status": "healthy"}
        payload = {"data": {"TransactionAmt": 20.0}}
        response = test_client.post("/predict/catboost", json=payload)
        assert response.status_code == 200
        assert response.json()["model_family"] == "catboost"
        assert test_client.post("/predict", json=payload).status_code == 404
        metrics = test_client.get("/metrics/")
        assert metrics.status_code == 200
        assert 'endpoint="/predict/catboost"' in metrics.text


def test_invalid_scoring_mode_fails_startup() -> None:
    with (
        pytest.raises(ValueError, match="FDS_SCORING_MODE"),
        serving_client("invalid-mode"),
    ):
        pytest.fail("An invalid scoring mode must stop startup.")
