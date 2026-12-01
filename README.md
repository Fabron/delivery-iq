# DeliveryIQ

An end-to-end machine learning engineering project
for food delivery ETA prediction.

DeliveryIQ demonstrates a reproducible ML training
pipeline, containerized model inference, automated
testing and performance optimization using an
independently generated synthetic logistics dataset.

## Project Overview

The objective is to predict total delivery duration
at the moment an order is placed.

The synthetic simulator models:

- Marketplace demand and courier supply
- Restaurant preparation
- Courier assignment delays
- Collection and delivery distances
- Traffic conditions
- Concurrent preparation and courier travel
- Customer handoff

No proprietary company data is used in the simulator.

## Architecture

```mermaid
flowchart TD
    A[YAML Configuration] --> B[Synthetic Simulator]
    B --> C[Parquet Dataset]
    C --> D[Data Validation]
    D --> E[Feature Engineering]
    E --> F[Model Training]
    F --> G[Model Evaluation]
    F --> H[Versioned Model Artifact]

    I[HTTP Request] --> J[FastAPI]
    J --> K[Pydantic Validation]
    K --> L[Shared Feature Engineering]
    L --> M[XGBoost Inference]
    H --> M
    M --> N[Prediction Response]
    M --> O[Application Logs]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Data generation | NumPy, pandas |
| Data storage | Apache Parquet |
| Analytics | DuckDB |
| Machine learning | scikit-learn, XGBoost |
| Model persistence | joblib |
| API | FastAPI, Uvicorn |
| Request validation | Pydantic |
| Testing | pytest |
| Containerization | Docker |
| Configuration | YAML |
| Version control | Git |

## Machine Learning

The simulator generates 100,000 synthetic orders.

Models are evaluated using chronological splits:

- Training: 70,000 orders
- Validation: 15,000 orders
- Test: 15,000 orders

Model candidates include:

- Historical median
- Logistics-based heuristic
- Linear regression
- Random forest
- XGBoost

XGBoost was selected using validation MAE.

### Held-out Test Results

| Model | MAE (min) | RMSE | P90 Error | R2 |
|---|---:|---:|---:|---:|
| Historical median | 7.074 | 9.180 | 14.274 | -0.014 |
| Logistics heuristic | 2.825 | 3.563 | 5.858 | 0.847 |
| XGBoost | 2.725 | 3.427 | 5.644 | 0.859 |

XGBoost achieved a 61.5% reduction in MAE against
the historical median baseline and approximately
3.6% against the logistics heuristic.

These results are based on synthetic data and
do not establish real-world predictive accuracy.

## Engineering Features

- Reproducible synthetic data generation
- Explicit prediction-time feature contract
- Protection against target leakage
- Shared training and serving feature transformations
- Model serialization and version metadata
- REST inference API
- Input validation and error handling
- Request IDs and inference latency logging
- Health and readiness endpoints
- 24 automated unit and integration tests
- Non-root Docker runtime
- Separate training and serving dependencies

## Container Optimization

The original container included development,
training and GPU-related dependencies that were
unnecessary for CPU inference.

The optimized container uses CPU-only XGBoost,
dedicated serving requirements and controlled
numerical-library threading.

Docker image inspection measurements:

| Version | Reported Size |
|---|---:|
| Original | 532.61 MB |
| Optimized | 157.59 MB |

Image size reduction: 70.41%.

## Performance Benchmarks

Sequential HTTP benchmark:

- Apple Silicon Mac
- 500 measured requests per environment
- 20 warm-up requests
- Identical request payload
- Same trained model artifact
- Persistent HTTP client connection

| Metric | Local | Original Docker | Optimized Docker |
|---|---:|---:|---:|
| Requests/sec | 418.65 | 236.27 | 302.14 |
| P50 latency (ms) | 2.087 | 3.927 | 3.129 |
| P95 latency (ms) | 3.003 | 6.052 | 4.202 |
| P99 latency (ms) | 5.353 | 10.934 | 5.801 |
| Error rate | 0% | 0% | 0% |
| Predicted ETA (min) | 35.3 | 35.3 | 35.3 |

Observed original-to-optimized changes:

- 27.9% higher sequential throughput
- 30.6% lower P95 latency
- 46.9% lower P99 latency
- Identical predictions for the tested payload

These are individual local benchmark runs,
not maximum concurrent capacity or production
performance guarantees.

## Getting Started

### Install Dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Generate Data and Train Model

```bash
python -m src.data.simulator
python -m src.data.validation
python -m src.models.train
```

### Run Tests

```bash
python -m pytest tests/ -v
```

### Run API Locally

```bash
python -m uvicorn src.api.main:app \
  --host 127.0.0.1 \
  --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

### Run with Docker

Generate the model artifact before building
the container.

```bash
docker build -t delivery-iq:1.2.0 .

docker run --rm \
  --name delivery-iq \
  -p 127.0.0.1:8000:8000 \
  delivery-iq:1.2.0
```

### Benchmark API

```bash
python benchmarks/benchmark_api.py \
  --url http://127.0.0.1:8000 \
  --requests 500
```

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| / | GET | Service information |
| /health | GET | Liveness check |
| /ready | GET | Model readiness |
| /model/info | GET | Model metadata |
| /predict | POST | ETA prediction |
| /docs | GET | Interactive API documentation |

## Example Prediction Request

```json
{
  "hour_of_day": 18,
  "day_of_week": 4,
  "order_demand": 140,
  "available_couriers": 55,
  "traffic_index": 1.25,
  "estimated_prep_minutes": 15,
  "estimated_collect_distance_km": 2.5,
  "delivery_distance_km": 4.5
}
```

Example predicted ETA: 35.3 minutes.

## Roadmap

- [x] Synthetic marketplace simulator
- [x] Data validation
- [x] Feature engineering
- [x] Model training and evaluation
- [x] REST inference microservice
- [x] Automated testing
- [x] Docker deployment
- [x] Container optimization
- [x] Sequential API benchmarking
- [ ] GitHub Actions CI
- [ ] Kubernetes deployment
- [ ] Helm configuration
- [ ] Concurrent load testing
- [ ] Horizontal Pod Autoscaling
- [ ] Interactive frontend
- [ ] Cloud deployment

## Limitations

The project uses synthetic data and simplified
marketplace assumptions. Real-world deployment
would require representative training data,
additional security controls, model monitoring,
distribution-shift evaluation, capacity testing
and operational validation.

## Kubernetes Deployment

DeliveryIQ runs in a local Kind Kubernetes cluster.

Infrastructure features:

- Kubernetes Deployment and ClusterIP Service
- CPU and memory requests and limits
- Startup, readiness and liveness probes
- Automatic replacement of deleted Pods
- Metrics Server resource monitoring
- CPU-based Horizontal Pod Autoscaler
- Minimum 2 and maximum 4 inference replicas
- Target CPU utilization of 70%

Automatic scaling from 2 to 4 replicas and
back to 2 replicas was observed in a local
autoscaling experiment.

## Concurrent Load Testing

Locust runs inside the Kubernetes cluster and
sends randomized prediction requests through
the Kubernetes Service.

| Metric | 10 Users | 50 Users |
|---|---:|---:|
| Requests processed | 16,092 | 145,047 |
| Observed current RPS | 278.1 | 825.6 |
| P50 latency (ms) | 4 | 26 |
| P95 latency (ms) | 9 | 62 |
| P99 latency (ms) | 18 | 81 |
| Mean latency (ms) | 4.85 | 29.76 |
| Failed requests | 0 | 0 |

The heavy-load test demonstrated approximately
800-850 requests per second during its steady
portion, with zero recorded request failures.

These results represent local synthetic load
tests, not production capacity guarantees.

The independent contribution of autoscaling
to throughput has not yet been isolated.


## Live Demo

Dashboard:
https://delivery-iq-ynzuu4jh2a-nn.a.run.app/dashboard

API documentation:
https://delivery-iq-ynzuu4jh2a-nn.a.run.app/docs

## Cloud Deployment

DeliveryIQ is deployed to Google Cloud Run in
northamerica-northeast1.

Cloud infrastructure includes:

- Google Cloud Build
- Google Artifact Registry
- Linux AMD64 container runtime
- Managed autoscaling
- HTTPS endpoint
- Startup readiness probe

The model was independently retrained on AMD64
Linux using the reproducible synthetic training
pipeline.

Cloud model evaluation:

- MAE: 2.723 minutes
- RMSE: 3.426 minutes
- R2: 0.8588
- Example ETA prediction: 35.45 minutes

These results are based on synthetic data.
Local load-test results are not Cloud Run
performance measurements.
