# DeliveryIQ

**An end-to-end machine learning project for predicting food delivery ETAs.**

DeliveryIQ is a personal project I built to work through the practical steps of taking a machine learning model from an idea to a running application. It starts with simulated delivery orders, trains and evaluates an ETA model, and makes predictions through an API hosted on Google Cloud Run.

Along the way, I explored how to package the application with Docker, automate testing and deployment, measure performance, and see what happens when delivery conditions change. I also used a local Kubernetes cluster to learn about running and scaling the service. **No proprietary company data is used.**

[Try the ETA dashboard](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/dashboard) · [View the monitoring dashboard](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/monitoring) · [Explore the interactive guide](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/learn) · [API documentation](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/docs) · [Model details](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/model/manifest)

![CI](https://github.com/Fabron/delivery-iq/actions/workflows/ci.yml/badge.svg)

If you want to understand how the pieces fit together, start with the [code walkthrough](docs/CODE_WALKTHROUGH.md). The [architecture notes](docs/ARCHITECTURE.md) explain the design choices and trade-offs.

## What I built

| Area | What it does |
|---|---|
| Data | Generates 100,000 synthetic delivery orders and checks them for missing or inconsistent values. |
| Model | Trains several models, compares them with simpler ETA estimates, and evaluates the selected model on later orders. |
| Prediction API | Uses FastAPI to validate requests and return an ETA from an already-trained model. |
| Web pages | Lets people try ETA inputs, explore how the model works, and view saved monitoring results. |
| Docker | Packages the API, model and required Python packages into an image that can run consistently. |
| Automated checks and deployment | Uses GitHub Actions to test the project and deploy a candidate version to Cloud Run before sending it traffic. |
| Local Kubernetes | Uses Kind, Helm and load tests to explore multiple instances, scaling and resource limits. |
| Model checks | Tests performance under simulated delivery disruptions and checks whether model results meet defined thresholds. |

## Results from the experiments

These numbers come from recorded experiments. They **do not** describe a live food delivery system or current Google Cloud Run capacity.

| Measure | Recorded result |
|---|---:|
| Simulated dataset | 100,000 orders |
| XGBoost mean absolute error on held-out data | 2.725 minutes |
| Improvement over the delivery-based heuristic | About 3.6% lower mean absolute error |
| Historical Docker image reduction, measured using image inspection | 70.4% (532.61 MB to 157.59 MB) |
| Lean-container sequential HTTP benchmark | 302.14 requests/second; 95th-percentile response time of 4.202 ms |
| Local Kubernetes load experiment | 825.6 current requests/second; 95th-percentile response time of 62 ms; 0 failures in 145,047 requests |

**How to read these numbers:** Mean absolute error (MAE) is how far predictions were from the simulated delivery times, on average. The 95th-percentile response time (p95) means 95% of measured requests finished within that time. The image sizes and benchmarks are historical results from particular builds, not necessarily the latest image. See [how the benchmarks were run](docs/BENCHMARKS.md).

## How the project works

```mermaid
flowchart TD
    A[Simulation settings] --> B[Generate synthetic delivery orders]
    B --> C[Validate data and prepare model inputs]
    C --> D[Train and evaluate models using time-based splits]
    D --> E[Save trained model]
    E --> F[Test simulated disruptions]
    E --> G[Check minimum quality requirements]
    F --> H[Record model and file versions]
    G --> H
    H --> I[Build Docker image]
    I --> J[Deploy candidate on Cloud Run]
    J --> K[Test candidate, then send it traffic]
    I --> L[Run local Kubernetes experiments]
    L --> M[Collect local metrics with Prometheus and Grafana]
    N[User] --> O[FastAPI validates input and predicts ETA]
    E --> O
    O --> P[ETA response and dashboard]
    F --> Q[Saved monitoring dashboard]
```

There are two separate parts to keep in mind. **Training** creates and saves a model. **Serving** loads that saved model and answers requests; it does not retrain on every prediction.

## How the model was evaluated

I generated 100,000 orders and split them **by time**: 70% for training, 15% for choosing a model, and 15% for a final held-out evaluation. I compared linear regression, random forest and XGBoost on validation MAE, then refitted the selected model using the first 85% of orders.

I also compared it with a historical median and a simple estimate based on how deliveries work.

| Method | MAE (minutes) | RMSE | 90th-percentile absolute error | R² |
|---|---:|---:|---:|---:|
| Historical median | 7.074 | 9.180 | 14.274 | -0.014 |
| Delivery-based heuristic | 2.825 | 3.563 | 5.858 | 0.847 |
| XGBoost | 2.725 | 3.427 | 5.644 | 0.859 |

The historical Linux cloud training run recorded an MAE of 2.723 minutes. These are results **against the synthetic simulator**, not actual customer deliveries. The advantage over the delivery-based heuristic is modest; that is worth keeping visible rather than overselling the model.

## Run it locally

From the repository root, use Python 3.12:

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

Open <http://127.0.0.1:8000/dashboard> or <http://127.0.0.1:8000/monitoring>.

The generated data and model files are intentionally left out of Git. Run the commands above to generate the required artifacts **before** building the Docker image.

```bash
docker build -t delivery-iq:2.0.0 .
docker run --rm -p 127.0.0.1:8000:8000 delivery-iq:2.0.0
```

## Try the prediction API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health`, `/ready` | Checks whether the server responds and whether the model loaded. |
| POST | `/predict` | Predicts delivery time. |
| GET | `/model/info` | Shows model and evaluation details. |
| GET | `/model/monitoring` | Shows the saved results of simulated disruption tests. |
| GET | `/model/manifest` | Shows model and source file identifiers. |
| GET | `/dashboard`, `/monitoring`, `/learn` | Opens the interactive pages. |
| GET | `/docs`, `/openapi.json` | Shows the API definition. |
| GET | `/metrics` | Exposes Prometheus metrics when enabled. |

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"hour_of_day":18,"day_of_week":4,"order_demand":140,"available_couriers":55,"traffic_index":1.25,"estimated_prep_minutes":15,"estimated_collect_distance_km":2.5,"delivery_distance_km":4.5}'
```

The historical local model returned approximately 35.3 minutes for this example. Retraining can change the number.

## Where to find things

```text
configs/           Settings for simulation and model quality checks
src/data/          Generate and validate delivery data
src/features/      Prepare inputs the same way for training and prediction
src/models/        Train, predict, check model quality and track model files
src/monitoring/    Run offline disruption tests and measure changes
src/api/           API routes, request validation and interactive pages
infrastructure/    Local Kubernetes, Helm, Prometheus and Grafana setup
benchmarks/        Performance test scripts and saved results
scripts/           Deployment smoke tests
tests/              Unit and integration tests
.github/workflows/ Automated tests and cloud deployment
```

## What this project does not prove

DeliveryIQ is a learning and portfolio project, **not a production logistics service**. The data is synthetic and does not model a complete shared marketplace where couriers move between simultaneous orders. The monitoring dashboard shows results generated offline, not live prediction drift. The model has not been validated on real deliveries or across real markets.

The quality thresholds are example engineering rules, not business service-level commitments. Running the same synthetic test set repeatedly is not a replacement for genuinely new external evaluation data. The public demo has basic protections but has not undergone a full security audit or a real production rollback drill. Local load tests should not be interpreted as guaranteed cloud performance.

More detail: [Model card](docs/MODEL_CARD.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmark method](docs/BENCHMARKS.md) · [Operating guide](docs/RUNBOOK.md) · [Security notes](SECURITY.md).
