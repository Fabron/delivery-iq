from fastapi.testclient import TestClient
from src.api.main import app


def test_dashboard_page():
    with TestClient(app) as client:
        response = client.get("/dashboard")

        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "DeliveryIQ" in response.text


def test_dashboard_stylesheet():
    with TestClient(app) as client:
        response = client.get("/static/dashboard.css")

        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]


def test_dashboard_javascript():
    with TestClient(app) as client:
        response = client.get("/static/dashboard.js")

        assert response.status_code == 200
        assert "/predict" in response.text
