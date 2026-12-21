from fastapi.testclient import TestClient
import pandas as pd

from vora_fds.serving import main as api_main
from vora_fds.serving.main import app

client = TestClient(app)

def test_predict_endpoint():

    sample_request = {
     "data": {
        "TransactionDT": 86400,
        "TransactionAmt": 100.0,
        "card1": 1234,
        "card2": 111,
        "card3": 150,
        "card4": "visa",
        "addr1": 100
      }
    }

    response = client.post("/predict", json=sample_request)

    assert response.status_code == 200
    assert "fraud_prediction" in response.json()
    assert "fraud_probability" in response.json()


def test_predict_endpoint_response_contract_remains_legacy_lightgbm_only():

    sample_request = {
     "data": {
        "TransactionDT": 86400,
        "TransactionAmt": 100.0,
        "card1": 1234,
        "card2": 111,
        "card3": 150,
        "card4": "visa",
        "addr1": 100
      }
    }

    response = client.post("/predict", json=sample_request)

    assert response.status_code == 200
    assert set(response.json()) == {"fraud_probability", "fraud_prediction"}


def test_predict_endpoint_logs_legacy_lightgbm_metadata_with_success_status(monkeypatch):
    logged_events = []
    monkeypatch.setattr(api_main, "log_api_metric", logged_events.append)

    sample_request = {
     "data": {
        "TransactionDT": 86400,
        "TransactionAmt": 100.0,
        "card1": 1234,
        "card2": 111,
        "card3": 150,
        "card4": "visa",
        "addr1": 100
      }
    }

    response = client.post("/predict", json=sample_request)

    assert response.status_code == 200
    assert logged_events[-1]["endpoint"] == "/predict"
    assert logged_events[-1]["model_version"] == "v1"
    assert logged_events[-1]["model_family"] == "lightgbm"
    assert logged_events[-1]["status"] == "success"
    assert "fraud_probability" in logged_events[-1]
    assert "fraud_prediction" in logged_events[-1]
    assert "threshold" not in logged_events[-1]
    assert "feature_count" not in logged_events[-1]


def test_predict_endpoint_logs_legacy_lightgbm_error_status(monkeypatch):
    logged_events = []
    monkeypatch.setattr(api_main, "predictor", FailingPredictorV1())
    monkeypatch.setattr(api_main, "log_api_metric", logged_events.append)

    response = client.post("/predict", json={"data": {"TransactionAmt": 100.0}})

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction error"}
    assert logged_events[-1] == {
        "endpoint": "/predict",
        "model_version": "v1",
        "model_family": "lightgbm",
        "status": "error",
    }


def test_predict_catboost_endpoint_returns_catboost_contract(monkeypatch):
    monkeypatch.setattr(api_main, "catboost_predictor", FakePredictorV2())

    response = client.post("/predict/catboost", json={"data": {"TransactionAmt": 100.0}})

    assert response.status_code == 200
    assert response.json() == {
        "fraud_probability": 0.91,
        "fraud_prediction": 1,
        "threshold": 0.1,
        "model_version": "catboost-v0.5.0-20261216T140000Z-0123abcd",
        "model_family": "catboost",
        "feature_count": 831,
    }


def test_predict_catboost_endpoint_logs_catboost_metadata_with_success_status(monkeypatch):
    logged_events = []
    monkeypatch.setattr(api_main, "catboost_predictor", FakePredictorV2())
    monkeypatch.setattr(api_main, "log_api_metric", logged_events.append)

    response = client.post("/predict/catboost", json={"data": {"TransactionAmt": 100.0}})

    assert response.status_code == 200
    assert logged_events[-1] == {
        "endpoint": "/predict/catboost",
        "model_version": "catboost-v0.5.0-20261216T140000Z-0123abcd",
        "model_family": "catboost",
        "status": "success",
        "fraud_probability": 0.91,
        "fraud_prediction": 1,
        "threshold": 0.1,
        "feature_count": 831,
    }


def test_predict_catboost_endpoint_returns_controlled_error(monkeypatch):
    monkeypatch.setattr(api_main, "catboost_predictor", FailingPredictorV2())

    response = client.post("/predict/catboost", json={"data": {"TransactionAmt": 100.0}})

    assert response.status_code == 500
    assert response.json() == {"detail": "CatBoost prediction error"}


def test_predict_catboost_endpoint_logs_error_status(monkeypatch):
    logged_events = []
    monkeypatch.setattr(api_main, "catboost_predictor", FailingPredictorV2())
    monkeypatch.setattr(api_main, "log_api_metric", logged_events.append)

    response = client.post("/predict/catboost", json={"data": {"TransactionAmt": 100.0}})

    assert response.status_code == 500
    assert logged_events[-1] == {
        "endpoint": "/predict/catboost",
        "model_version": "unknown",
        "model_family": "catboost",
        "status": "error",
    }


class FakePredictorV2:
    def predict(self, input_df):
        return pd.DataFrame(
            {
                "fraud_probability": [0.91],
                "fraud_prediction": [1],
                "threshold": [0.10],
                "model_version": ["catboost-v0.5.0-20261216T140000Z-0123abcd"],
                "model_family": ["catboost"],
                "feature_count": [831],
            }
        )


class FailingPredictorV2:
    def predict(self, input_df):
        raise RuntimeError("simulated CatBoost failure")


class FailingPredictorV1:
    def predict(self, input_df):
        raise RuntimeError("simulated v1 failure")
