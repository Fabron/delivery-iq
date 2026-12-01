import logging
import os
import time
import uuid

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse
)

from src.models.predict import ETAPredictor

from src.api.observability import (
    ObservabilityMiddleware,
    record_prediction,
    metrics_response
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "artifacts/eta_model.joblib"
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting DeliveryIQ")

    app.state.predictor = None

    try:
        app.state.predictor = ETAPredictor(
            MODEL_PATH
        )

        logger.info("Model loaded successfully")

    except Exception:
        logger.exception("Model loading failed")

    yield

    app.state.predictor = None

    logger.info("Stopping DeliveryIQ")


app = FastAPI(
    title="DeliveryIQ",
    description="ML-powered delivery ETA service",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():

    return {
        "service": "DeliveryIQ",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health")
def health():

    return {"status": "healthy"}


@app.get("/ready")
def readiness(request: Request):

    if request.app.state.predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not ready"
        )

    return {"status": "ready"}


@app.get("/model/info")
def model_info(request: Request):

    predictor = request.app.state.predictor

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    return predictor.info()


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    payload: PredictionRequest,
    request: Request
):

    predictor = request.app.state.predictor

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    request_id = str(uuid.uuid4())

    start = time.perf_counter()

    try:

        eta = predictor.predict(
            payload.model_dump()
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        record_prediction(
            predictor.model_name,
            elapsed_ms / 1000
        )

        logger.info(
            "prediction_completed "
            "request_id=%s latency_ms=%.2f",
            request_id,
            elapsed_ms
        )

        return PredictionResponse(
            predicted_eta_minutes=eta,
            model_name=predictor.model_name,
            model_version=predictor.model_version,
            inference_time_ms=round(elapsed_ms, 3),
            request_id=request_id
        )

    except Exception:

        logger.exception(
            "Prediction failed: %s",
            request_id
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )


# Interactive frontend
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(
        STATIC_DIR / "dashboard.html",
        media_type="text/html"
    )


# Application security middleware
from src.api.security import SecurityMiddleware

app.add_middleware(SecurityMiddleware)


# Application observability
app.add_middleware(ObservabilityMiddleware)


@app.get("/metrics", include_in_schema=False)
def metrics():
    if os.getenv("METRICS_ENABLED", "false").lower() != "true":
        raise HTTPException(status_code=404)

    return metrics_response()


# ML monitoring dashboard
from src.api.model_monitoring import router as monitoring_router

app.include_router(monitoring_router)


@app.get("/monitoring", include_in_schema=False)
def monitoring_dashboard():
    return FileResponse(
        STATIC_DIR / "monitoring.html",
        media_type="text/html"
    )


# Model lineage metadata
from src.api.model_registry import router as registry_router

app.include_router(registry_router)

# Interactive model methodology guide
@app.get("/learn", include_in_schema=False)
def learning_page():
    return FileResponse(STATIC_DIR / "learn.html", media_type="text/html")
