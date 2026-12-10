# Walking through the DeliveryIQ code

This guide follows the project from generating simulated delivery orders to answering an HTTP prediction request. It also explains where to start if you want to change something or debug a problem.

[README and setup](../README.md#run-it-locally) · [Why it is structured this way](ARCHITECTURE.md) · [Model details](MODEL_CARD.md) · [Interactive learning guide](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/learn)

**Before starting:** The data is simulated. The model's accuracy describes how it performs against that simulator, not real customer orders. The public app is a portfolio demonstration.

## 1. There is more than one entry point

An **entry point** is where a particular job begins. A machine learning project can have different starting points for generating data, training a model, answering API requests and deploying code.

| What you want to do | Run or inspect | Entry point |
|---|---|---|
| Generate synthetic orders | `python -m src.data.simulator` | `src/data/simulator.py`, `main()` |
| Validate the dataset | `python -m src.data.validation` | `src/data/validation.py`, main guard |
| Train and evaluate models | `python -m src.models.train` | `src/models/train.py`, `main()` |
| Run disruption tests | `python -m src.monitoring.scenarios --samples 5000` | `src/monitoring/scenarios.py`, `main()` |
| Check model quality | `python -m src.models.quality_gate` | `src/models/quality_gate.py`, `main()` |
| Record model file details | `python -m src.models.registry` | `src/models/registry.py`, `main()` |
| Start the web API | `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000` | FastAPI object `app` in `src/api/main.py` |
| Test the code | `python -m pytest tests/ -q` | Test functions discovered by pytest |
| Run the Docker container | `docker run ...` | `Dockerfile`, `CMD` and Uvicorn |
| Run automated checks or deploy | GitHub Actions | `.github/workflows/ci.yml` and `deploy.yml` |

When you run `python -m src.models.train`, Python executes that module as a program. Code inside `if __name__ == "__main__":` runs when a file is started directly, not simply imported by another module. With `src.api.main:app`, Uvicorn instead imports the FastAPI **object** named `app` and starts serving requests.

## 2. The overall path

```mermaid
flowchart TD
  C["configs/simulation.yaml"] --> S["src/data/simulator.py"]
  S --> P["data/raw/deliveries.parquet"]
  P --> V["src/data/validation.py"]
  P --> T["src/models/train.py"]
  T --> F["src/features/engineering.py"]
  T --> A["artifacts/eta_model.joblib"]
  A --> M["src/monitoring/scenarios.py"]
  A --> Q["src/models/quality_gate.py"]
  M --> R["src/models/registry.py"]
  Q --> R
  R --> L["artifacts/model_manifest.json"]
  A --> API["src/api/main.py and ETAPredictor"]
  M --> API
  L --> API
  API --> UI["/predict, /dashboard, /monitoring, /learn"]
```

**The key distinction:** Training creates and saves a model. The API loads the saved model and uses it for each request. It doesn't train again when someone asks for an ETA.

## 3. Why the folders are separated

```text
configs/                   Settings for simulation and model quality
src/data/                  Generate and validate orders
src/features/              Build model inputs consistently
src/models/                Train, predict, check quality and record model details
src/monitoring/            Run offline disruption and distribution tests
src/api/                   API routes, schemas, middleware and web pages
src/api/static/            HTML, CSS and JavaScript for the UI
tests/                     Automated checks
artifacts/                 Generated models and reports (not in Git)
data/raw/                  Generated Parquet data (not in Git)
infrastructure/            Local Kubernetes and monitoring setup
benchmarks/                Scripts and historical performance results
scripts/                   Quick HTTP checks after deployment
.github/workflows/         Automated testing and deployment
Dockerfile                 Instructions for building and starting the API image
requirements*.txt          Full project packages and smaller serving packages
docs/                      Technical explanations and operating instructions
```

I separated the code **by what each part is responsible for**. That makes it easier to find a problem and change one part without rewriting the rest of the application. It also makes testing more focused. For example, changing a model input requires checking training and serving together; changing the web page's wording should not require retraining.

## 4. How the synthetic orders are created

**Start with:** `src/data/simulator.py`, then follow `load_config()` → `simulate_deliveries(config)` → `main()`.

`load_config()` reads `configs/simulation.yaml` using `yaml.safe_load`. The defaults include **100,000 orders, 90 days, 20 zone IDs and a random seed of 42**. NumPy generates variation in demand, courier supply, traffic, preparation and distance. Pandas builds the table and saves it as `data/raw/deliveries.parquet`.

The simplified delivery process includes calculations such as:

```python
supply_pressure = demand / couriers
courier_arrival = assignment_time + collect_travel
pickup_time = np.maximum(actual_prep, courier_arrival)
actual_eta = pickup_time + deliver_travel + handoff
```

`np.maximum()` is important here. The restaurant may prepare the order while the courier is travelling there. Pickup happens when **both** are ready; adding preparation and arrival time would wrongly assume they happen one after the other.

The dataset includes values known or estimated when an order is placed **and** values that only become known afterward, such as actual preparation and delivery time. Those actual outcomes are useful labels for training, but must not be given to the model as prediction inputs. That mistake is called **target leakage**.

**Limit:** The simulator handles orders individually rather than simulating a changing marketplace with couriers moving among simultaneous orders. It includes `zone_id`, but does not model sophisticated geography based on that ID.

## 5. Checking the generated data

**File:** `src/data/validation.py`

`validate_deliveries(df)` checks that the dataset has the required columns and valid values. It looks for empty or repeated records, missing numbers, impossible timestamps, zero or negative courier supply, invalid durations and inconsistent computed results.

It also recalculates expected pickup and delivery times to see whether the generated columns agree with those calculations. It returns an object like:

```python
{"passed": True, "rows": 100000, "errors": []}
```

If the data fails validation, the standalone command exits with an error. That lets the automated build stop **before** training on broken data.

## 6. Building the model inputs

**File:** `src/features/engineering.py`

The feature builder turns a row of delivery data into the exact columns the model expects. The nine inputs are:

| Input | Why it matters |
|---|---|
| `hour_of_day`, `day_of_week` | Delivery conditions can vary by time and day. |
| `order_demand`, `available_couriers` | How busy the marketplace is compared with available supply. |
| `traffic_index` | Approximate effect of traffic. |
| `estimated_prep_minutes` | How long the restaurant is expected to need. |
| `estimated_collect_distance_km` | Approximate distance to reach the restaurant. |
| `delivery_distance_km` | Distance from restaurant to customer. |
| `supply_pressure` | Demand divided by available couriers; calculated inside the feature builder. |

Simplified implementation:

```python
def build_features(df):
    features = df.copy()
    if (features["available_couriers"] <= 0).any():
        raise ValueError("Courier supply must be positive")
    features["supply_pressure"] = (
        features["order_demand"] / features["available_couriers"]
    )
    return features[FEATURE_COLUMNS]
```

`FEATURE_COLUMNS` stores both **which features** to use and **their order**. `build_target(df)` returns the true simulated ETA used during training.

Training and prediction call this same feature-building code so they don't calculate inputs differently. Engineers call this avoiding **training–serving skew**.

## 7. How training works

**File:** `src/models/train.py`

Read the `main()` function from top to bottom before trying to understand every imported package.

1. Load the synthetic orders saved as Parquet and validate them.
2. Read settings and sort orders by timestamp.
3. Split into **70% earlier orders for training**, **15% for model selection**, and **15% later orders for testing**.
4. Build features (inputs) and targets (the delivery times we want to predict).
5. Establish simple comparisons: the historical median and a delivery-based heuristic.
6. Train `LinearRegression`, `RandomForestRegressor` and `XGBRegressor`.
7. Pick the ML model with the lowest **validation mean absolute error**.
8. Fit that model again using training plus validation (the first 85%).
9. Test it on the untouched final 15% and compare it against the simple methods.
10. Save the fitted model as `artifacts/eta_model.joblib` and metrics as `artifacts/evaluation.json`.

In scikit-learn-style code, `model.fit(X, y)` means **learn from examples and their known outcomes**. `model.predict(X)` means **make estimates for new examples**. Mean absolute error (MAE) measures the average number of minutes by which predictions miss the true delivery time.

The recorded XGBoost result was approximately **2.725 minutes test MAE** versus **2.825 minutes** for the delivery-based heuristic. That's a small improvement, and only on synthetic data.

The saved `joblib` object includes the fitted model, model name, logical version, feature names and evaluation metrics. These generated files are created locally or during automated builds; they are not committed to Git.

## 8. Testing unusual conditions, checking quality and tracking versions

These are three related but different steps.

**Disruption tests — `src/monitoring/scenarios.py`:** `run_monitoring()` creates an independent simulated reference and compares it with five scenarios: normal conditions, fewer couriers, heavy traffic, unexpected restaurant preparation delays and combined disruption. `src/monitoring/drift.py` calculates changes in feature distributions using **Population Stability Index (PSI)** and the **Kolmogorov–Smirnov (KS) test**. It also measures accuracy, large errors and whether the model tends to predict too high or too low when the simulated actual ETA is known. Results are saved to `artifacts/monitoring_report.json`.

The monitoring dashboard **reads that saved offline report**. It does not continuously collect live production drift. Unexpected preparation delays can hurt predictions even if the estimated-preparation input looks unchanged.

**Model checks — `src/models/quality_gate.py`:** the file reads `configs/model_quality.json` and the saved test results. It stops the build if requirements aren't met: MAE at most 3, RMSE at most 4, 90th-percentile absolute error at most 7, R² at least 0.8, and at least 1% improvement over the heuristic. It also confirms feature compatibility. These are example thresholds, not real business service commitments.

**Version details — `src/models/registry.py`:** `create_manifest()` writes a record of the accepted model, source commit, relevant file hashes, dependency information and feature names to `artifacts/model_manifest.json`. These details help explain **which model was created from which code and files**. This is a local metadata file, not a hosted model registry such as MLflow. A checksum identifies file contents but does not prove who created them.

## 9. How an HTTP request gets a prediction

Start the server with:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

At startup, FastAPI's **lifespan** code creates an `ETAPredictor` using the model path in `MODEL_PATH` and stores it in `app.state.predictor`. The model is loaded once per running application process, not from disk for every request. If loading fails, the error is logged and the readiness endpoint returns **503**.

```mermaid
sequenceDiagram
  participant C as Client
  participant A as FastAPI
  participant P as Pydantic validation
  participant E as ETA predictor
  participant F as Feature builder
  participant X as Saved model
  C->>A: POST /predict with JSON
  A->>P: Check required fields and ranges
  P-->>A: Valid input or HTTP 422
  A->>E: predict(payload.model_dump())
  E->>F: Build nine features from one input row
  F-->>E: Features in expected order
  E->>X: model.predict(features)
  X-->>E: Predicted ETA
  E-->>A: Checked, rounded ETA
  A-->>C: JSON response
```

The main files are:

- **`src/api/schemas.py`:** Pydantic defines what a valid prediction request looks like. Missing or invalid values, including a courier count of zero, produce an HTTP **422** response.
- **`src/api/main.py`:** the `/predict` route gets the loaded predictor, records request details and response timing, and returns the result. Unexpected inference failures return **500**; a missing or unloaded model returns **503**.
- **`src/models/predict.py`:** `ETAPredictor` loads the saved model with `joblib.load`, checks that its feature list matches `FEATURE_COLUMNS`, converts request data into a one-row DataFrame, builds features, calls the model, checks for invalid numbers and rounds/clamps the answer.

A quick distinction that helps debugging:

- `/health` answers: **Is the process responding?**
- `/ready` answers: **Did the model load so requests can be served?**
- Model evaluation answers: **How close are predictions to known outcomes?**

A healthy process is not proof of an accurate model.

Try a request after completing the README setup:

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"hour_of_day":18,"day_of_week":4,"order_demand":140,"available_couriers":55,"traffic_index":1.25,"estimated_prep_minutes":15,"estimated_collect_distance_km":2.5,"delivery_distance_km":4.5}'
```

The historical local result was about **35.3 minutes**. Retraining can change the output.

## 10. Web pages, request checks and application metrics

`src/api/main.py` serves HTML, CSS and JavaScript from `src/api/static/` at `/dashboard`, `/monitoring` and `/learn`.

The learning page explains the model using interactive graphics. It is **not another separately trained predictor**. The monitoring page displays the saved offline scenario report.

Other files have narrower responsibilities:

- `src/api/model_monitoring.py`: returns the saved report at `/model/monitoring`.
- `src/api/model_registry.py`: returns the model manifest at `/model/manifest`.
- `src/api/security.py`: adds basic security headers, checks prediction request body sizes and can limit requests **per application instance**. This is not distributed authentication or protection against all abuse.
- `src/api/observability.py`: records request counts, errors and response times for Prometheus. The `/metrics` endpoint is configurable and not public by default.

**Application performance and model accuracy are different things.** API p95 latency and HTTP errors tell us about the service. MAE and prediction bias tell us about model quality when actual outcomes are known.

## 11. Why these Python packages and tools?

| Package or tool | Where it's used | Why it's there |
|---|---|---|
| NumPy | Data simulation, scoring and monitoring | Generate repeatable random values and perform numerical calculations. |
| pandas | Simulation, training, features and inference | Work with tabular data and timestamps. |
| PyYAML | Simulation settings | Read configuration files rather than hard-code values. |
| PyArrow and Parquet | Stored dataset | Save and load a compact column-based table without setting up a database. |
| scikit-learn | Models and evaluation | Use a familiar `.fit()` and `.predict()` interface for model comparisons. |
| XGBoost / `xgboost-cpu` | Training and serving | Train a gradient-boosted tree model for structured numeric data; use CPU-focused dependencies in the serving image. |
| joblib | Model artifact | Save and reload the trained estimator. Only load trusted artifacts. |
| FastAPI | Web service | Define request routes and generate API documentation. |
| Pydantic | Request validation | Reject missing, unexpected or invalid prediction inputs. |
| Uvicorn | API startup | Run the FastAPI application. |
| SciPy | Distribution-change analysis | Calculate the two-sample KS statistic. |
| `prometheus-client` | Local application metrics | Record counters and response-time measurements. |
| pytest and httpx | Tests and HTTP checks | Check functions, endpoints and expected behavior. |
| Docker | Application packaging | Run the API with the model and its required dependencies. |
| GitHub Actions | Automated test and deployment workflows | Repeat checks and release steps after code changes. |

There are **two sets of packages**: `requirements.txt` for development, training and testing, and `requirements-serving.txt` for the smaller prediction-serving environment. This repository does **not** use Poetry. Airflow, Kubeflow, MLflow, JFrog Artifactory, AWS EKS, DynamoDB, Kafka and Iceberg are also **not implemented here**; they may be useful technologies to learn, but they should not be described as DeliveryIQ components.

## 12. Docker, automated testing and cloud deployment

**Dockerfile:** starts with `python:3.12-slim`, installs serving dependencies, copies the source and **already-generated** model/report files, runs the service as a non-root user and starts Uvicorn. It defines a readiness-related health check. Docker does **not** retrain the model when the container starts. If the required generated artifacts are missing, the Docker `COPY` step fails.

**`.github/workflows/ci.yml`:** on a clean GitHub runner, it installs the packages, generates and validates the data, trains the model, runs monitoring and model checks, records model details, executes tests, builds and starts the Docker image and checks HTTP endpoints. This tests whether the project can be rebuilt from a checkout without storing the generated model in Git.

**`.github/workflows/deploy.yml`:** a separately triggered release runs the checks again, authenticates to Google Cloud, pushes the image to Artifact Registry and deploys a **Cloud Run version with no initial user traffic**. It tests the new version, shifts traffic to it and then verifies the live service. On a specified post-release failure, it attempts to restore the earlier traffic setting. Cloud permissions, repository variables and services must already be configured.

**Local Kubernetes:** the Kind, Helm, Prometheus and Grafana files under `infrastructure/` are learning and load-testing tools. The live public site runs on **Google Cloud Run**, not on a laptop or a Kind cluster.

## 13. How I'd navigate a problem in this repository

Use **MAP → TRACE → TEST → CHANGE**:

1. **Map:** skim the README, entry points, tests and dependencies.
2. **Trace:** find the shortest path from the reported problem to the code responsible for it.
3. **Test:** reproduce the behavior and check what should happen, including edge cases.
4. **Change:** make the smallest safe fix, run a relevant test, then run broader tests.

| Problem | Start here | Why |
|---|---|---|
| `/predict` returns 422 | `src/api/schemas.py`, `tests/test_api.py` | The request was rejected before prediction. |
| Predictions change after a feature update | `src/features/engineering.py`, `src/models/train.py`, `src/models/predict.py` | Training and serving must expect the same inputs. |
| `/ready` returns 503 | `Dockerfile`, API lifespan code, `ETAPredictor.__init__` | The model may be missing, incompatible or unable to load. |
| Docker can't find the model | README setup, `.gitignore`, `Dockerfile` | The generated model is deliberately not stored in Git. |
| Monitoring results look unusual | `src/monitoring/scenarios.py`, `src/monitoring/drift.py` | The page shows deliberately generated offline scenarios. |
| Requests return 429 or 413 | `src/api/security.py` | Request rate or request body size is being limited. |
| A new feature isn't visible online | GitHub workflows, active Cloud Run version, `scripts/smoke_test.py` | Pushing code and deploying a new live version are separate steps. |

Useful VS Code features are **Go to Definition**, **Find All References**, and repository-wide search. From the terminal:

```bash
rg 'if __name__ == "__main__"|app = FastAPI|@app\.(get|post)' src
rg 'build_features|joblib.load|model.predict' src
python -m pytest tests/ -q
```

## 14. What I would be careful not to overclaim

- Accuracy on synthetic data is not a promise of accuracy on real orders or in different cities.
- The same held-out test period can become less informative if it is used repeatedly to guide changes.
- The monitoring page does not collect continuously updated production data.
- The manifest describes files and versions; it is not a full remote model registry or a signed security record.
- Basic request limiting does not replace a security review or system-wide abuse protection.
- Historical local Docker and Kubernetes results do not measure the live Cloud Run service's capacity.
- Deploying to a new Google Cloud account requires cloud configuration and permissions.

For operations, see [RUNBOOK.md](RUNBOOK.md). For actual measured results and limitations, see [BENCHMARKS.md](BENCHMARKS.md).

**A useful exercise:** Follow one `/predict` request from the API schema through the feature builder and saved model to the JSON response. Then explain what would need to change—and what would need to be retrained—if you added a new model input.
