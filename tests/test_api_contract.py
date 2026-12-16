import sys
from collections.abc import Iterator
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Protocol, Self

import prometheus_client
import pytest
from fastapi.testclient import TestClient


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
            model_version="v2",
            model_family="catboost",
            feature_count=831,
        )


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with pytest.MonkeyPatch.context() as patch:
        for module_name, class_name, predictor in (
            ("ml.inference.predict", "FraudPredictor", LightGBMStub),
            ("ml.inference.predict_v2", "FraudPredictorV2", CatBoostStub),
        ):
            stub_module = ModuleType(module_name)
            setattr(stub_module, class_name, predictor)
            patch.setitem(sys.modules, module_name, stub_module)

        registry = prometheus_client.CollectorRegistry()
        for name in ("Counter", "Histogram", "make_asgi_app"):
            factory = getattr(prometheus_client, name)
            patch.setattr(prometheus_client, name, partial(factory, registry=registry))

        entry_point = Path(__file__).resolve().parents[1] / "api" / "main.py"
        spec = spec_from_file_location("api._contract_test_main", entry_point)
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "log_api_metric", lambda _event: None)
        with TestClient(module.app) as test_client:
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
    response = client.post("/predict/v2", json={"data": {"TransactionAmt": 20.0}})

    assert response.status_code == 200
    assert response.json() == {
        "fraud_probability": 0.25,
        "fraud_prediction": 1,
        "threshold": 0.10,
        "model_version": "v2",
        "model_family": "catboost",
        "feature_count": 831,
    }


@pytest.mark.parametrize("endpoint", ["/predict", "/predict/v2"])
@pytest.mark.parametrize("payload", [{}, {"data": []}])
def test_invalid_scoring_request(
    client: TestClient, endpoint: str, payload: dict[str, object]
) -> None:
    response = client.post(endpoint, json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "data"]
