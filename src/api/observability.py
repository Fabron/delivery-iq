import time

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)

from starlette.responses import Response


HTTP_REQUESTS = Counter(
    "deliveryiq_http_requests_total",
    "Completed HTTP requests",
    ["method", "endpoint", "status"]
)

HTTP_DURATION = Histogram(
    "deliveryiq_http_request_duration_seconds",
    "Application request processing duration",
    ["method", "endpoint"],
    buckets=(
        0.001, 0.0025, 0.005, 0.01,
        0.025, 0.05, 0.075, 0.1,
        0.25, 0.5, 1, 2.5, 5
    )
)

ACTIVE_REQUESTS = Gauge(
    "deliveryiq_active_requests",
    "Currently active HTTP requests"
)

INFERENCE_DURATION = Histogram(
    "deliveryiq_model_inference_duration_seconds",
    "Model prediction computation duration",
    ["model"],
    buckets=(
        0.0005, 0.001, 0.0025,
        0.005, 0.01, 0.025, 0.05,
        0.1, 0.25, 0.5, 1
    )
)

PREDICTIONS = Counter(
    "deliveryiq_predictions_total",
    "Successful model predictions",
    ["model"]
)


KNOWN_ENDPOINTS = {
    "/",
    "/health",
    "/ready",
    "/predict",
    "/model/info",
    "/model/monitoring",
    "/model/manifest",
    "/monitoring",
    "/dashboard",
    "/docs",
    "/openapi.json"
}

KNOWN_METHODS = {
    "GET", "POST", "HEAD", "OPTIONS",
    "PUT", "PATCH", "DELETE"
}


class ObservabilityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["path"] == "/metrics"
        ):
            await self.app(scope, receive, send)
            return

        path = scope["path"]

        if path.startswith("/static/"):
            endpoint = "/static"
        elif path in KNOWN_ENDPOINTS:
            endpoint = path
        else:
            endpoint = "other"

        method = scope["method"]

        if method not in KNOWN_METHODS:
            method = "OTHER"

        status = "500"
        start = time.perf_counter()

        ACTIVE_REQUESTS.inc()

        async def tracked_send(message):
            nonlocal status

            if message["type"] == "http.response.start":
                status = str(message["status"])

            await send(message)

        try:
            await self.app(
                scope,
                receive,
                tracked_send
            )

        finally:
            duration = time.perf_counter() - start

            ACTIVE_REQUESTS.dec()

            HTTP_REQUESTS.labels(
                method=method,
                endpoint=endpoint,
                status=status
            ).inc()

            HTTP_DURATION.labels(
                method=method,
                endpoint=endpoint
            ).observe(duration)


def record_prediction(model_name, duration_seconds):
    PREDICTIONS.labels(
        model=model_name
    ).inc()

    INFERENCE_DURATION.labels(
        model=model_name
    ).observe(duration_seconds)


def metrics_response():
    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )
