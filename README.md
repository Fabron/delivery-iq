# DeliveryIQ

**End-to-end machine learning engineering end to end workflow for food delivery ETA prediction.**

DeliveryIQ is a personal portfolio project that takes synthetic marketplace data from simulation and model training through a containerized inference API, local Kubernetes scaling, automated cloud releases and offline model robustness evaluation. No proprietary company data is used.

[ETA dashboard](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/dashboard) · [ML monitoring dashboard](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/monitoring) · [API documentation](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/docs) · [Model lineage](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/model/manifest)

![CI](https://github.com/Fabron/delivery-iq/actions/workflows/ci.yml/badge.svg)

**[Interactive model methodology guide](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/learn)** — explore the delivery lifecycle, feature engineering, XGBoost, evaluation and model interpretation with interactive charts and sliders. [Source HTML](src/api/static/learn.html).

**[Source code walkthrough](docs/CODE_WALKTHROUGH.md)** — Follow the complete project execution path from synthetic data generation through feature engineering, model training, evaluation, HTTP inference, testing, and CI/CD. Includes entry points, function-level explanations, dependency choices, and troubleshooting tips.

## Results at a glance

| Metric | Recorded result |
|---|---:|
| Synthetic dataset | 100,000 orders |
| Held-out XGBoost MAE (local) | 2.725 min |
| MAE improvement vs. logistics heuristic | ~3.6% |
| Historical container size reduction | 70.4% (532.61 → 157.59 MB) |
| Optimized sequential HTTP benchmark | 302.14 requests/s; p95 4.202 ms |
| Local Kubernetes heavy-load experiment | 825.6 current requests/s; p95 62 ms; 0/145,047 failures |

These are historical synthetic/local experiments, not current cloud capacity, commercial outcomes or guarantees. The optimized image size predates later features. See [benchmark methodology](docs/BENCHMARKS.md).

## Architecture

```mermaid
flowchart TD
    A[Simulation config] --> B[Synthetic orders / Parquet]
    B --> C[Validation and shared features]
    C --> D[Chronological training and evaluation]
    D --> E[Model artifact]
    E --> F[Offline stress tests]
    E --> G[Quality gates]
    F --> H[Lineage manifest]
    G --> H
    H --> I[Docker image]
    I --> J[Cloud Run candidate]
    J --> K[Smoke tests and traffic promotion]
    I --> L[Local Kind / Helm]
    L --> M[Prometheus / Grafana]
    N[Client] --> O[FastAPI validation and inference]
    E --> O
    O --> P[ETA response / dashboard]
    F --> Q[Monitoring dashboard]
```

[Architecture and engineering decisions](docs/ARCHITECTURE.md) · [Model card](docs/MODEL_CARD.md) · [Operations runbook](docs/RUNBOOK.md) · [Security](SECURITY.md) · [Code Walkthrough](docs/CODE_WALKTHROUGH.md)

## Engineering capabilities

| Layer | Implementation |
|---|---|
| Data and ML | NumPy, pandas, Parquet, scikit-learn, XGBoost; shared feature contract; chronological splits; baseline comparisons |
| Serving | FastAPI, Pydantic, Uvicorn, joblib; readiness, request IDs, validation and interactive UI |
| Packaging | Non-root Docker image, CPU-only XGBoost, separate serving dependencies, thread controls |
| Local infrastructure | Kind, Kubernetes, Helm, resource requests/limits, probes, HPA, Locust |
| Cloud delivery | Cloud Run, Artifact Registry, GitHub Actions, Workload Identity Federation; candidate smoke checks, promotion and conditional rollback |
| Observability | Prometheus counters/histograms and Grafana dashboards in local Kubernetes |
| Model monitoring | Offline PSI/KS drift analysis, prediction and target distributions, MAE/RMSE/bias under five synthetic scenarios |
| Lifecycle | Configurable acceptance gates; model/report checksums and Git lineage metadata |

## Model evaluation

100,000 orders are split chronologically into 70% training, 15% validation and 15% test. Linear regression, random forest and XGBoost compete on validation MAE; the winner is refitted on the first 85% before held-out evaluation. Historical median and logistics heuristic serve as baselines.

| Model | MAE (min) | RMSE | P90 absolute error | R² |
|---|---:|---:|---:|---:|
| Historical median | 7.074 | 9.180 | 14.274 | -0.014 |
| Logistics heuristic | 2.825 | 3.563 | 5.858 | 0.847 |
| XGBoost | 2.725 | 3.427 | 5.644 | 0.859 |

The historical Linux cloud training run recorded MAE 2.723 minutes. These results measure performance against the simulator, not actual delivery data.

## Quick start

From the repository root with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.simulator
python -m src.data.validation
python -m src.models.train
python -m src.monitoring.scenarios --samples 5000
python -m src.models.quality_gate
python -m src.models.registry
python -m pytest tests/ -q
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/dashboard or http://127.0.0.1:8000/monitoring. Generated data and artifacts are ignored by Git; generate all four required artifacts before building the image.

```bash
docker build -t delivery-iq:2.0.0 .
docker run --rm -p 127.0.0.1:8000:8000 delivery-iq:2.0.0
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health`, `/ready` | Process health and model readiness |
| POST | `/predict` | ETA inference |
| GET | `/model/info` | Model and evaluation metadata |
| GET | `/model/monitoring` | Offline stress-test report |
| GET | `/model/manifest` | Artifact identity and provenance |
| GET | `/dashboard`, `/monitoring` | Interactive interfaces |
| GET | `/docs`, `/openapi.json` | API contract |
| GET | `/metrics` | Prometheus exposition when enabled |

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"hour_of_day":18,"day_of_week":4,"order_demand":140,"available_couriers":55,"traffic_index":1.25,"estimated_prep_minutes":15,"estimated_collect_distance_km":2.5,"delivery_distance_km":4.5}'
```

The historical local model predicted 35.3 minutes for this payload. Retraining may change the result.

## Repository layout

```text
configs/          Simulation and quality policy
src/data/         Simulation and validation
src/features/     Shared feature contract
src/models/       Training, prediction, quality gate, lineage
src/monitoring/   Offline drift and stress tests
src/api/          Serving, middleware, dashboards
infrastructure/   Kubernetes, Helm, Prometheus, Grafana
benchmarks/       Historical benchmark evidence and load scripts
scripts/          Deployment smoke tests
tests/            Unit and integration tests
.github/workflows/ CI and manual CD
```

## Scope and limitations

This is an educational portfolio implementation, not a production logistics system. The simulator draws per-order conditions rather than simulating a shared evolving marketplace. Offline stress tests are not continuous live drift monitoring. Quality thresholds are illustrative; repeated evaluation on a fixed synthetic test split does not replace a fresh external test set. The public demo uses process-local rate limiting, not distributed abuse protection. A full dependency/container security audit and production rollback drill have not been completed. Local Kubernetes results do not establish cloud throughput. See the model card and security notes for details.
