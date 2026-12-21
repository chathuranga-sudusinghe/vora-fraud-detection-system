"""Owner-run smoke check for the API and an approved LightGBM bundle."""

from importlib import import_module

import pytest
from fastapi.testclient import TestClient


def test_predict_scores_a_synthetic_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FDS_SCORING_MODE", "dual")
    api = import_module("vora_fds.serving.main")
    monkeypatch.setattr(api, "log_api_metric", lambda _event: None)

    with TestClient(api.app) as client:
        response = client.post(
            "/predict",
            json={
                "data": {
                    "TransactionDT": 86400,
                    "TransactionAmt": 100.0,
                    "card1": 1234,
                    "card2": 111,
                    "card3": 150,
                    "card4": "visa",
                    "addr1": 315,
                }
            },
        )

    assert response.status_code == 200, response.text
    result = response.json()
    assert set(result) == {"fraud_probability", "fraud_prediction"}
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["fraud_prediction"] in (0, 1)
