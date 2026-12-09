# DeliveryIQ — End-to-End Code Walkthrough

This guide is a map of the **actual DeliveryIQ codebase**: where execution begins, how synthetic data becomes a trained ETA model, how a request is served, and why the repository separates responsibilities. It is intended for readers who want to clone, run, understand, and extend the project.

**Start here:** [README and quick start](../README.md#quick-start) · [Architecture decisions](ARCHITECTURE.md) · [Model card](MODEL_CARD.md) · [Interactive ML methodology guide](https://delivery-iq-ynzuu4jh2a-nn.a.run.app/learn)

> **Scope:** All training data is simulated. The metrics are measured against the simulator, not real orders. The public API is an educational demonstration, not a production logistics decision system.

## 1. The mental model: there is more than one entry point

A Python ML project usually has different entry points for *training*, *serving*, *testing*, and *deployment*. In DeliveryIQ:

| Goal | Run / inspect | Entry point |
| --- | --- | --- |
| Generate data | `python -m src.data.simulator` | `src/data/simulator.py` → `main()` |
| Validate data | `python -m src.data.validation` | `src/data/validation.py` → `if __name__ == "__main__"` |
| Train model | `python -m src.models.train` | `src/models/train.py` → `main()` |
| Run robustness scenarios | `python -m src.monitoring.scenarios --samples 5000` | `src/monitoring/scenarios.py` → `main()` |
| Apply acceptance gates | `python -m src.models.quality_gate` | `src/models/quality_gate.py` → `main()` |
| Write model lineage | `python -m src.models.registry` | `src/models/registry.py` → `main()` |
| Start the API | `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000` | FastAPI `app` in `src/api/main.py` |
| Run tests | `python -m pytest tests/ -q` | Pytest discovers `test_*` functions |
| Start the container | `docker run ...` | `Dockerfile` → `CMD` → Uvicorn |
| Run CI or cloud deployment | GitHub Actions | `.github/workflows/ci.yml` and manual `deploy.yml` |

`python -m src.models.train` executes the module as a program. The familiar `if __name__ == "__main__": main()` block avoids starting training when a different file simply imports a function. In contrast, `src.api.main:app` instructs Uvicorn to import an **object** named `app` from a Python module and serve it.

### Complete offline-to-online lifecycle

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
  A --> API["src/api/main.py + ETAPredictor"]
  M --> API
  L --> API
  API --> UI["/predict · /dashboard · /monitoring · /learn"]
```

**Crucial distinction:** every incoming API request **uses** an already-trained model. The API does **not** retrain the model on each request.

## 2. How to read the directory structure

```text
configs/                   Simulation parameters and model quality thresholds
src/data/                  Synthetic generation and validation
src/features/              Shared prediction-time feature contract
src/models/                Training, predictor, acceptance checks, lineage
src/monitoring/            Offline scenarios and drift statistics
src/api/                   HTTP routes, schemas, middleware, static web UI
src/api/static/            Dashboard and guide HTML/CSS/JavaScript
tests/                     Automated behavior and regression tests
artifacts/                 Generated model, manifest and reports (gitignored)
data/raw/                  Generated Parquet data (gitignored)
infrastructure/            Local Kind/Kubernetes/Helm/metrics setup
benchmarks/                Historical performance experiments and test scripts
scripts/                   HTTP smoke tests
.github/workflows/         CI and manual Cloud Run deployment
Dockerfile                 Serving-only container build and startup
requirements*.txt          Full development vs. smaller serving dependencies
docs/                      Technical explanations and operational notes
```

The boundaries are intentionally **by responsibility**, not one giant `main.py`. This limits what a change needs to affect and gives tests a clear target. It also makes it easier to see which operations require retraining: e.g., changing a feature definition is not just a frontend change.

## 3. Synthetic delivery generation (`src/data/simulator.py`)

**Start with:** `load_config()` → `simulate_deliveries(config)` → `main()`.

`load_config()` reads `configs/simulation.yaml` using `yaml.safe_load`. The default config specifies **100,000 orders**, **90 days**, **20 zone IDs** and a **random seed of 42**. NumPy generates demand, supply, distances, traffic and preparation-time variation; pandas handles timestamps, the resulting table, and writing `data/raw/deliveries.parquet`.

The simulator models the delivery lifecycle using relationships including:

```python
supply_pressure = demand / couriers
courier_arrival = assignment_time + collect_travel
pickup_time = np.maximum(actual_prep, courier_arrival)
actual_eta = pickup_time + deliver_travel + handoff
```

**Why `maximum` rather than addition for pickup?** Restaurant preparation and courier approach can overlap. The order cannot be picked up until **both** are ready. Summing those times would wrongly assume fully sequential steps.

The generated dataset contains two kinds of columns: information plausibly available at order creation (e.g., demand, estimated prep time) and **realized outcomes** (e.g., actual prep, travel and ETA). That distinction is vital to prevent target leakage.

**Limit:** this is a per-order synthetic approximation, not an evolving shared marketplace where couriers actually move among concurrent orders. `zone_id` is generated, but does not independently drive a sophisticated geography model.

## 4. Data validation (`src/data/validation.py`)

`validate_deliveries(df)` checks the schema, nonempty data, missing and duplicate values, numeric finiteness, time bounds, positive supply, nonnegative durations and consistency of derived calculations. For instance, it independently recomputes the expected pickup time and ETA and compares those with the generated columns.

It returns a dictionary such as `{"passed": True, "rows": 100000, "errors": []}`. The standalone module exits with a failure status when validation fails. **Why it matters:** CI can stop the pipeline before training on malformed data.

## 5. Feature engineering (`src/features/engineering.py`)

**This is the shared contract between training and inference.** `FEATURE_COLUMNS` sets the nine feature names **and their order**:

| Source input | Derived? | Role |
| --- | --- | --- |
| `hour_of_day`, `day_of_week` | No | Time context |
| `order_demand`, `available_couriers` | No | Marketplace supply and demand |
| `traffic_index` | No | Traffic factor |
| `estimated_prep_minutes` | No | Estimate available before fulfillment |
| `estimated_collect_distance_km`, `delivery_distance_km` | No | Travel distances |
| `supply_pressure` | **Yes** | Demand divided by available couriers |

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

`build_target(df)` returns `actual_eta_minutes`. The **actual** prep, assignment, waiting, travel and ETA outcomes must not be included among prediction-time features: those values would not be available when an ETA is requested. Shared feature construction reduces **training–serving skew**, because `train.py` and `predict.py` call the same code.

## 6. Training and model choice (`src/models/train.py`)

Read `main()` **from top to bottom**, not every imported library first:

1. Read the generated Parquet data and validate it.
2. Load the simulation configuration and sort by `order_timestamp`.
3. Split chronologically into **70% training, 15% validation, 15% held-out test**.
4. Use `build_features()` and `build_target()` on each split.
5. Build comparison baselines: historical median and a domain-inspired logistics heuristic.
6. Fit `LinearRegression`, `RandomForestRegressor` and `XGBRegressor` on training rows.
7. Choose the **ML candidate** with lowest *validation* MAE.
8. Refit the chosen estimator on training **plus** validation (first 85%).
9. Score held-out test data and compare against the baselines.
10. Save `artifacts/eta_model.joblib` using `joblib.dump` and `artifacts/evaluation.json`.

`model.fit(X, y)` means **learn from labeled examples**. `model.predict(X)` means **estimate targets for examples**. MAE is the mean absolute error in minutes. The domain heuristic is an especially useful baseline because it is already tailored to delivery mechanics.

**Historical result:** XGBoost achieved around **2.725 minutes test MAE**, compared with **2.825 minutes** for the heuristic. This is a modest benefit **on synthetic data**, not validated improvement on commercial deliveries.

The serialized joblib object contains the fitted estimator, its name, logical version, feature list and held-out evaluation metrics. These are generated locally or in CI rather than stored directly in Git.

## 7. Offline stress tests, quality checks and lineage

These components have different jobs; don't confuse them.

**`src/monitoring/scenarios.py`:** `run_monitoring()` compares an independent simulated reference against **five scenarios**: normal conditions, courier shortage, traffic disruption, hidden restaurant preparation delay and combined disruption. `src/monitoring/drift.py` computes PSI and two-sample KS for distribution changes, plus MAE, RMSE, signed bias and P90 absolute error when synthetic labels are available. Results go into `artifacts/monitoring_report.json`.

**Key limitation:** the monitoring dashboard displays a *saved offline report*. It is **not continuous real-world monitoring** or a streaming feedback loop. A preparation delay that affects actual outcome without changing the estimated-prep input can degrade accuracy even when input features look stable.

**`src/models/quality_gate.py`:** reads `configs/model_quality.json` and the model's test metrics. Its illustrative policy requires MAE ≤ 3, RMSE ≤ 4, P90 error ≤ 7, R² ≥ 0.8, and at least 1% MAE improvement over the domain heuristic. It also checks feature compatibility. Failure produces a nonzero exit code, blocking the workflow.

**`src/models/registry.py`:** `create_manifest()` checks the accepted model and report identities, hashes the model and relevant files using SHA-256, records the Git revision, dependencies and feature metadata, then writes `artifacts/model_manifest.json`. This is **lineage metadata**, not a hosted feature/model registry such as MLflow. Hashes establish artifact identity, but do not by themselves provide signed provenance.

## 8. The request path: FastAPI → validated data → model → response

The live server starts via:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**At process startup**, `src/api/main.py` uses FastAPI's **lifespan** to create an `ETAPredictor` from `MODEL_PATH` and save it in `app.state.predictor`. The model is loaded **once per application process**, rather than read from disk on every request. If loading fails, the app logs it and `/ready` reports **503**.

**On `POST /predict`:**

```mermaid
sequenceDiagram
  participant C as Client
  participant A as FastAPI
  participant P as Pydantic schema
  participant E as ETAPredictor
  participant F as build_features
  participant X as Fitted model
  C->>A: POST /predict JSON
  A->>P: Validate input fields and ranges
  P-->>A: Validated data or HTTP 422
  A->>E: predict(payload.model_dump())
  E->>F: Convert to one-row DataFrame and build nine features
  F-->>E: Ordered feature columns
  E->>X: model.predict(features)
  X-->>E: Numeric ETA
  E-->>A: Finite, nonnegative rounded ETA
  A-->>C: PredictionResponse JSON
```

**Actual relevant files:**

- `src/api/schemas.py`: `PredictionRequest` uses **Pydantic** field bounds and forbids unexpected fields. A zero courier count, invalid time or missing input produces HTTP **422**.
- `src/api/main.py`: the `/predict` endpoint obtains the loaded predictor, adds a request ID, tracks latency and wraps unexpected inference failures as HTTP **500**; an unavailable model returns **503**.
- `src/models/predict.py`: `ETAPredictor.__init__()` uses `joblib.load`, checks that saved feature order matches `FEATURE_COLUMNS`, and exposes model metadata. `.predict()` builds a one-row DataFrame, calls the shared feature builder, invokes the fitted estimator, rejects non-finite values and rounds/clamps the result.

**Health is not readiness or accuracy:** `/health` means the process responds; `/ready` means a model was successfully loaded; neither proves model quality.

Try the endpoint after completing the README quick start:

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"hour_of_day":18,"day_of_week":4,"order_demand":140,"available_couriers":55,"traffic_index":1.25,"estimated_prep_minutes":15,"estimated_collect_distance_km":2.5,"delivery_distance_km":4.5}'
```

The historical local model returned around **35.3 minutes** for these values. Regeneration or dependency changes may alter the number.

## 9. Frontend, middleware and operational signals

`src/api/main.py` mounts the static content under `/static` and serves `/dashboard`, `/monitoring` and `/learn` from HTML files in `src/api/static/`. `/monitoring` visualizes an existing offline report; `/learn` is an interactive **educational** guide with browser-driven graphics, not a second trained predictor.

Other routes and concerns are deliberately separated:

- `src/api/model_monitoring.py` exposes the saved report at `/model/monitoring`.
- `src/api/model_registry.py` exposes the saved manifest at `/model/manifest`.
- `src/api/security.py` attaches security headers, checks prediction-body size and can apply **process-local** rate limiting; that is not distributed authentication/abuse protection.
- `src/api/observability.py` counts HTTP requests and records latency/inference Prometheus metrics. `/metrics` is configurable and is not public by default.

**Operational telemetry ≠ prediction performance.** HTTP p95 latency and error rate explain service behavior. MAE/bias explain model accuracy *only when labels are available*.

## 10. Which dependencies matter, and why?

| Library/tool | Used in | Why |
| --- | --- | --- |
| NumPy | Synthetic generation, scoring, drift | Seeded randomness and array math |
| pandas | Simulation, tabular features, training, inference | DataFrames, timestamps, sorting, Parquet I/O |
| PyYAML | `load_config` | Configuration outside Python source |
| PyArrow / Parquet | Raw dataset | Columnar persisted table, no database needed |
| scikit-learn | Linear regression, random forest, evaluation | Common `.fit()` / `.predict()` estimator interface |
| XGBoost; xgboost-cpu | Training; CPU inference image | Gradient-boosted trees suited to numeric/tabular predictors |
| joblib | Artifact serialization/load | Save and restore trusted fitted estimator; **never load untrusted joblib** |
| FastAPI / Pydantic | HTTP service / schemas | Endpoint routing, type validation, generated API docs |
| Uvicorn | Server and Docker `CMD` | Run FastAPI as an ASGI application |
| SciPy | Drift tests | Two-sample KS statistics |
| prometheus-client | HTTP monitoring | Counters, gauges, histograms |
| pytest / httpx | Tests / smoke tests | Automated checks and HTTP requests |
| Docker | Container image | Package model and application dependencies reproducibly |
| GitHub Actions | CI/CD | Automate rebuilds, tests, candidate deployment and verification |

There are **two dependency sets**: `requirements.txt` for development/training/testing and `requirements-serving.txt` for the leaner runtime. The project does **not** use Poetry for package management. Tools such as Airflow, Kubeflow, MLflow, JFrog, AWS EKS, DynamoDB, Kafka and Iceberg are not implemented here; conceptual knowledge of these should not be mistaken for repository usage.

## 11. Docker, CI and deployment: what happens after the code works?

**`Dockerfile`:** starts from `python:3.12-slim`, installs runtime-only requirements, copies source and **previously generated** artifacts, creates a non-root user, configures `/ready` health checks and runs Uvicorn. If required artifacts haven't been generated, Docker `COPY artifacts/...` fails. It does **not** run model training when a container starts.

**`.github/workflows/ci.yml`:** a clean GitHub runner installs dependencies, generates/validates data, trains/evaluates, builds monitoring/quality/lineage outputs, runs tests, builds/starts a Docker image and performs HTTP smoke checks. This shows that a checkout can build from source without storing model binaries in Git. It is a reproducibility check, not proof of correct behavior in every local environment.

**`.github/workflows/deploy.yml`:** manually triggered CD repeats the build and checks, authenticates to GCP using Workload Identity Federation, pushes to Artifact Registry, deploys a **no-traffic Cloud Run candidate**, smoke-tests it, promotes it, verifies production and attempts rollback on a specified post-promotion failure. This workflow assumes cloud IAM, registry, service and GitHub variables have already been configured; it is **not a one-command deployment to someone else's GCP account**.

Local Kind/Helm/Prometheus/Grafana assets under `infrastructure/` are for Kubernetes experiments. **The public demo is hosted by Cloud Run, not by a laptop or a live Kind cluster.**

## 12. How to navigate and modify this codebase

Use **MAP → TRACE → TEST → CHANGE**:

1. **Map**: read `README.md`, locate scripts, tests, requirements and process entry points.
2. **Trace**: identify the smallest path from a symptom to the responsible function.
3. **Test**: reproduce the failure and define the expected behavior, including edge cases.
4. **Change**: make the smallest safe change, run a focused test, then broader regression checks.

| Symptom / requested change | First places to inspect | Why |
| --- | --- | --- |
| `/predict` returns 422 | `src/api/schemas.py`, `tests/test_api.py` | Input contract rejects invalid fields or ranges |
| ETA differs after a feature change | `src/features/engineering.py` → `src/models/train.py` → `src/models/predict.py` | Training and model feature contract must agree |
| `/ready` returns 503 | `Dockerfile`, `src/api/main.py:lifespan`, `src/models/predict.py:__init__` | Model file missing, loading failure or incompatible runtime |
| Docker cannot copy a model | README offline commands, `.gitignore`, `Dockerfile` | Generated artifacts are intentionally not committed |
| Unexpected drift report | `src/monitoring/scenarios.py`, `src/monitoring/drift.py` | Report is offline and uses explicit synthetic scenarios |
| Request gets 429 or 413 | `src/api/security.py` | Rate limit or body-size constraint |
| Deployed changes do not appear | CI/CD workflow, active Cloud Run revision, `scripts/smoke_test.py` | Deployment is separate from pushing code |

Helpful VS Code actions: **Go to Definition**, **Find All References**, repository-wide search and terminal tests. Example searches:

```bash
rg 'if __name__ == "__main__"|app = FastAPI|@app\.(get|post)' src
rg 'build_features|joblib.load|model.predict' src
python -m pytest tests/ -q
```

### Why all these modules instead of one script?

The system has **different change frequencies and operational constraints**: a data generator may be extended, a model retrained, an API schema tightened or a deployment rolled back without rewriting every other layer. Explicit module boundaries make these changes more understandable and testable. The design remains deliberately small: it is one Python repository, not a large collection of unnecessary microservices.

## 13. Honest limitations and next steps

- Synthetic accuracy is **not** evidence of real ETA accuracy on new cities, weather conditions or markets.
- The fixed synthetic chronological test split can be overused when iterating; it is not an independent external evaluation.
- Monitoring scenarios are offline, not continuously populated from real events and labels.
- The lineage manifest is useful metadata, not a full remote model registry or signed supply-chain attestation.
- Process-local rate limiting and basic security middleware do not replace distributed protection or a security audit.
- Historical Docker/Kind performance measurements do not establish production Cloud Run throughput.
- The GitHub Actions CD workflow requires an existing, correctly configured cloud project.

For operating instructions, see [RUNBOOK.md](RUNBOOK.md); for measured historical results, see [BENCHMARKS.md](BENCHMARKS.md); for limitations and acceptance thresholds, see [MODEL_CARD.md](MODEL_CARD.md).

**Suggested learning exercise:** trace one `/predict` call from Pydantic validation through the feature builder to the fitted estimator and its JSON response. Then explain what needs to change—and be retrained—if a new model feature is introduced.
