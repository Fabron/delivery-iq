from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.observability import (
    ObservabilityMiddleware,
    metrics_response,
    record_prediction
)


def make_app():
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/metrics")
    def metrics():
        return metrics_response()

    app.add_middleware(
        ObservabilityMiddleware
    )

    return app


def test_metrics_endpoint():
    with TestClient(make_app()) as client:
        response = client.get("/metrics")

        assert response.status_code == 200
        assert "deliveryiq_active_requests" in response.text


def test_request_counter():
    with TestClient(make_app()) as client:
        client.get("/health")

        response = client.get("/metrics")

        assert "deliveryiq_http_requests_total" in response.text
        assert 'endpoint="/health"' in response.text


def test_request_histogram():
    with TestClient(make_app()) as client:
        client.get("/health")

        response = client.get("/metrics")

        assert (
            "deliveryiq_http_request_duration_seconds_bucket"
            in response.text
        )


def test_prediction_metrics():
    record_prediction("test-model", 0.003)

    with TestClient(make_app()) as client:
        response = client.get("/metrics")

        assert "deliveryiq_predictions_total" in response.text

        assert (
            "deliveryiq_model_inference_duration_seconds_bucket"
            in response.text
        )


def test_unknown_path_cardinality():
    with TestClient(make_app()) as client:
        client.get("/random-path-12345")

        response = client.get("/metrics")

        assert 'endpoint="other"' in response.text
        assert "random-path-12345" not in response.text
