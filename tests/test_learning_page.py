from fastapi.testclient import TestClient
from src.api.main import app


def test_learning_page():
    with TestClient(app) as client:
        response = client.get("/learn")
        assert response.status_code == 200
        assert "How delivery ETA prediction works" in response.text
        for path in ("/static/learn.css", "/static/learn.js"):
            assert client.get(path).status_code == 200
