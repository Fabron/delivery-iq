import json

from fastapi.testclient import TestClient

from src.api.main import app


def test_monitoring_page():
    with TestClient(app) as client:
        response = client.get("/monitoring")

        assert response.status_code == 200
        assert "ML Model Monitoring" in response.text


def test_monitoring_assets():
    with TestClient(app) as client:
        for path in [
            "/static/monitoring.css",
            "/static/monitoring.js"
        ]:
            assert client.get(path).status_code == 200


def test_monitoring_report(monkeypatch, tmp_path):
    report = {
        "model_name": "xgboost",
        "data_source": "synthetic_stress_test",
        "scenarios": {}
    }

    path = tmp_path / "report.json"

    path.write_text(json.dumps(report))

    monkeypatch.setenv(
        "MONITORING_REPORT_PATH",
        str(path)
    )

    with TestClient(app) as client:
        response = client.get("/model/monitoring")

        assert response.status_code == 200
        assert response.json() == report


def test_monitoring_missing_report(monkeypatch, tmp_path):

    monkeypatch.setenv(
        "MONITORING_REPORT_PATH",
        str(tmp_path / "missing.json")
    )

    with TestClient(app) as client:
        response = client.get("/model/monitoring")

        assert response.status_code == 503
