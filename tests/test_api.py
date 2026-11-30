import pytest

from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def payload():

    return {
        "hour_of_day": 18,
        "day_of_week": 4,
        "order_demand": 140,
        "available_couriers": 55,
        "traffic_index": 1.25,
        "estimated_prep_minutes": 15,
        "estimated_collect_distance_km": 2.5,
        "delivery_distance_km": 4.5
    }


def test_root(client):

    response = client.get("/")

    assert response.status_code == 200


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_readiness(client):

    response = client.get("/ready")

    assert response.status_code == 200


def test_model_info(client):

    response = client.get("/model/info")

    assert response.status_code == 200

    assert response.json()["model_name"] == "xgboost"


def test_valid_prediction(client, payload):

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    body = response.json()

    assert body["predicted_eta_minutes"] > 0
    assert body["inference_time_ms"] >= 0
    assert body["model_version"] == "1.0.0"
    assert body["request_id"]


def test_zero_couriers_rejected(client, payload):

    payload["available_couriers"] = 0

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_negative_distance_rejected(client, payload):

    payload["delivery_distance_km"] = -5

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_invalid_hour_rejected(client, payload):

    payload["hour_of_day"] = 30

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_missing_feature_rejected(client, payload):

    del payload["traffic_index"]

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_unexpected_feature_rejected(client, payload):

    payload["actual_eta_minutes"] = 30

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_repeated_prediction_consistent(client, payload):

    first = client.post("/predict", json=payload)
    second = client.post("/predict", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["predicted_eta_minutes"]
        == second.json()["predicted_eta_minutes"]
    )


def test_model_unavailable(client, payload):

    app.state.predictor = None

    readiness = client.get("/ready")
    prediction = client.post("/predict", json=payload)
    health = client.get("/health")

    assert readiness.status_code == 503
    assert prediction.status_code == 503
    assert health.status_code == 200
