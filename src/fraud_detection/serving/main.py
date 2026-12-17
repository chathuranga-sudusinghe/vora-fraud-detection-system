import logging
import os
import time

import pandas as pd
from fastapi import FastAPI, HTTPException

# Prometheus monitoring
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel

from fraud_detection.serving.model_bundles import LEGACY_LIGHTGBM_MODEL_VERSION
from fraud_detection.serving.predict_catboost import CatBoostPredictor
from fraud_detection.serving.predict_lightgbm import FraudPredictor
from fraud_detection.serving.telemetry.metrics_file_logger import log_api_metric

# -----------------------------
# Logging Configuration
# -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SCORING_MODE = os.getenv("FDS_SCORING_MODE", "dual")
if SCORING_MODE not in {"dual", "catboost-only"}:
    raise ValueError("FDS_SCORING_MODE must be 'dual' or 'catboost-only'.")


# -----------------------------
# App Initialization
# -----------------------------
app = FastAPI(title="Vora Fraud Detection System API")


# -----------------------------
# Prometheus Metrics
# -----------------------------
REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total API requests",
    ["endpoint", "model_version", "model_family", "status"],
)

REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "API request latency",
    ["endpoint", "model_version", "model_family", "status"],
)

# expose /metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# -----------------------------
# Load Model at Startup
# -----------------------------
predictor = FraudPredictor() if SCORING_MODE == "dual" else None
# CatBoost artifacts load lazily on the first CatBoost scoring request.
catboost_predictor = CatBoostPredictor()


LIGHTGBM_METRIC_LABELS = {
    "endpoint": "/predict",
    "model_family": "lightgbm",
}


# -----------------------------
# Input Schema
# -----------------------------
class TransactionInput(BaseModel):
    data: dict


# -----------------------------
# Root Endpoint
# -----------------------------
@app.get("/")
def root():
    return {"message": "Fraud API is running"}


# -----------------------------
# Health Endpoint
# -----------------------------
@app.get("/health")
def health():
    return {"status": "healthy"}


# -----------------------------
# LightGBM prediction endpoint
# -----------------------------
def predict(transaction: TransactionInput):
    if predictor is None:
        raise HTTPException(status_code=404, detail="Not Found")

    start_time = time.time()
    metric_labels = {
        **LIGHTGBM_METRIC_LABELS,
        "model_version": getattr(predictor, "model_version", LEGACY_LIGHTGBM_MODEL_VERSION),
    }

    try:
        logger.info("Received prediction request")

        df = pd.DataFrame([transaction.data])
        result = predictor.predict(df)

        response = {
            "fraud_probability": float(result["fraud_probability"].iloc[0]),
            "fraud_prediction": int(result["fraud_prediction"].iloc[0]),
        }

        # File-based metrics logging
        log_api_metric(
            {
                **metric_labels,
                "status": "success",
                "fraud_probability": response["fraud_probability"],
                "fraud_prediction": response["fraud_prediction"],
            }
        )

        latency = time.time() - start_time
        REQUEST_COUNT.labels(**metric_labels, status="success").inc()
        REQUEST_LATENCY.labels(**metric_labels, status="success").observe(latency)

        logger.info("Prediction successful")
        return response

    except Exception:
        logger.exception("Prediction failed")
        latency = time.time() - start_time
        log_api_metric(
            {
                **metric_labels,
                "status": "error",
            }
        )
        REQUEST_COUNT.labels(**metric_labels, status="error").inc()
        REQUEST_LATENCY.labels(**metric_labels, status="error").observe(latency)
        raise HTTPException(status_code=500, detail="Prediction error")


if SCORING_MODE == "dual":
    app.add_api_route("/predict", predict, methods=["POST"])


# -----------------------------
# CatBoost Prediction Endpoint
# -----------------------------
@app.post("/predict/catboost")
def predict_catboost(transaction: TransactionInput):
    return _predict_catboost(transaction, "/predict/catboost")


def predict_catboost_legacy(transaction: TransactionInput):
    return _predict_catboost(transaction, "/predict/v2")


if SCORING_MODE == "dual":
    app.add_api_route(
        "/predict/v2", predict_catboost_legacy, methods=["POST"], include_in_schema=False
    )


def _predict_catboost(transaction: TransactionInput, endpoint: str):
    start_time = time.time()
    metadata = getattr(catboost_predictor, "metadata", None)
    metric_labels = {
        "endpoint": endpoint,
        "model_version": metadata.get("model_version", "unknown")
        if isinstance(metadata, dict)
        else "unknown",
        "model_family": "catboost",
    }

    try:
        logger.info("Received CatBoost prediction request")

        df = pd.DataFrame([transaction.data])
        result = catboost_predictor.predict(df)

        response = {
            "fraud_probability": float(result["fraud_probability"].iloc[0]),
            "fraud_prediction": int(result["fraud_prediction"].iloc[0]),
            "threshold": float(result["threshold"].iloc[0]),
            "model_version": str(result["model_version"].iloc[0]),
            "model_family": str(result["model_family"].iloc[0]),
            "feature_count": int(result["feature_count"].iloc[0]),
        }
        metric_labels["model_version"] = str(response["model_version"])

        log_api_metric(
            {
                **metric_labels,
                "status": "success",
                "fraud_probability": response["fraud_probability"],
                "fraud_prediction": response["fraud_prediction"],
                "threshold": response["threshold"],
                "feature_count": response["feature_count"],
            }
        )

        latency = time.time() - start_time
        REQUEST_COUNT.labels(**metric_labels, status="success").inc()
        REQUEST_LATENCY.labels(**metric_labels, status="success").observe(latency)

        logger.info("CatBoost prediction successful")
        return response

    except Exception:
        logger.exception("CatBoost prediction failed")
        latency = time.time() - start_time
        log_api_metric(
            {
                **metric_labels,
                "status": "error",
            }
        )
        REQUEST_COUNT.labels(**metric_labels, status="error").inc()
        REQUEST_LATENCY.labels(**metric_labels, status="error").observe(latency)
        raise HTTPException(status_code=500, detail="CatBoost prediction error")
