from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.api.security import (
    SecurityMiddleware,
    SlidingWindowLimiter
)


def make_client(
    monkeypatch,
    enabled=True,
    client_limit=3,
    global_limit=100,
    max_bytes=1024
):
    monkeypatch.setenv(
        "RATE_LIMIT_ENABLED",
        str(enabled).lower()
    )
    monkeypatch.setenv(
        "RATE_LIMIT_PER_MINUTE",
        str(client_limit)
    )
    monkeypatch.setenv(
        "GLOBAL_RATE_LIMIT_PER_MINUTE",
        str(global_limit)
    )
    monkeypatch.setenv(
        "MAX_REQUEST_BYTES",
        str(max_bytes)
    )

    app = FastAPI()

    @app.post("/predict")
    async def predict(request: Request):
        return {
            "received": len(await request.body())
        }

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/ready")
    def ready():
        return {"status": "ready"}

    app.add_middleware(SecurityMiddleware)

    return TestClient(app)


def test_security_headers(monkeypatch):
    with make_client(monkeypatch) as client:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.headers[
            "X-Content-Type-Options"
        ] == "nosniff"

        assert response.headers[
            "X-Frame-Options"
        ] == "DENY"


def test_rate_limit(monkeypatch):
    with make_client(monkeypatch) as client:
        for _ in range(3):
            assert client.post(
                "/predict", json={}
            ).status_code == 200

        response = client.post("/predict", json={})

        assert response.status_code == 429
        assert int(response.headers["Retry-After"]) > 0


def test_global_rate_limit(monkeypatch):
    with make_client(
        monkeypatch,
        client_limit=100,
        global_limit=2
    ) as client:
        for _ in range(2):
            assert client.post(
                "/predict", json={}
            ).status_code == 200

        assert client.post(
            "/predict", json={}
        ).status_code == 429


def test_oversized_request(monkeypatch):
    with make_client(
        monkeypatch,
        max_bytes=100
    ) as client:
        response = client.post(
            "/predict",
            content="x" * 101
        )

        assert response.status_code == 413


def test_body_preserved(monkeypatch):
    with make_client(monkeypatch) as client:
        response = client.post(
            "/predict",
            content="12345"
        )

        assert response.status_code == 200
        assert response.json()["received"] == 5


def test_probes_exempt(monkeypatch):
    with make_client(
        monkeypatch,
        client_limit=1
    ) as client:
        client.post("/predict", json={})
        client.post("/predict", json={})

        for _ in range(10):
            assert client.get(
                "/health"
            ).status_code == 200

            assert client.get(
                "/ready"
            ).status_code == 200


def test_rate_limit_disabled(monkeypatch):
    with make_client(
        monkeypatch,
        enabled=False
    ) as client:
        for _ in range(10):
            assert client.post(
                "/predict", json={}
            ).status_code == 200


def test_sliding_window_expiry():
    limiter = SlidingWindowLimiter(
        limit=2,
        window=60
    )

    assert limiter.allow(0)[0]
    assert limiter.allow(1)[0]
    assert not limiter.allow(2)[0]
    assert limiter.allow(60)[0]


def test_forwarded_header_not_trusted(monkeypatch):
    with make_client(
        monkeypatch,
        client_limit=1
    ) as client:
        assert client.post(
            "/predict",
            json={},
            headers={"X-Forwarded-For": "1.2.3.4"}
        ).status_code == 200

        assert client.post(
            "/predict",
            json={},
            headers={"X-Forwarded-For": "5.6.7.8"}
        ).status_code == 429
