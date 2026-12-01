# Architecture and engineering decisions

## Data and inference boundaries

The simulator creates a chronological dataset with demand, supply, estimated preparation, traffic and travel distances. Preparation and courier arrival overlap: pickup occurs at the later of the two. Actual ETA is pickup plus delivery travel and handoff. Actual outcomes are labels or diagnostic fields, never prediction-time inputs. The shared feature builder derives supply pressure and selects nine ordered features. Training selects on validation MAE and refits before test evaluation. FastAPI loads the serialized model once during lifespan; readiness reports whether the model loaded successfully. Pydantic rejects invalid inputs.

## Deployment paths

```mermaid
flowchart LR
  A[GitHub main] --> B[CI: train, gate, test, build]
  A --> C[Manual CD: train, gate, test, build]
  C --> D[OIDC / WIF]
  D --> E[Artifact Registry]
  E --> F[Cloud Run tagged candidate]
  F --> G[Smoke tests]
  G --> H[Production traffic]
  H --> I[Verify or restore previous traffic]
  J[Local image] --> K[Kind / Helm]
  K --> L[ClusterIP / HPA]
  K --> M[Prometheus / Grafana]
```

CI and CD train separately; passing CI does not promote an immutable CI artifact. CD runs tests and quality gates again. The Git SHA identifies source, while the manifest checksum identifies the serialized model. The image tag can be overwritten on rerun; a digest is a stronger image identifier. The manifest is metadata, not an independent model registry or cryptographic signature.

## Decisions and trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| Synthetic data | Reproducible, no customer data | Simulator fidelity limits conclusions |
| Chronological split | Mimics future prediction | Fixed synthetic split can be overused |
| XGBoost vs heuristic | Validation-based model selection | Small gain against strong heuristic |
| CPU-only serving dependencies | Smaller inference image | Separate environment compatibility must be maintained |
| Shared feature builder | Reduces training-serving skew | Exact contract changes require coordination |
| Kind and Helm | Reproducible local deployment and HPA experiments | Not a managed production cluster |
| Cloud Run | Managed HTTPS, scaling and revision routing | Cold starts and service quotas; public demo costs |
| WIF | Avoid stored service-account keys | IAM and trust conditions still require maintenance |
| Offline report | Cheap read-only serving | Cannot detect live drift |
| Fixed acceptance gates | Fail fast before publishing | No champion comparison or independently calibrated SLA |
| Local Prometheus | Bounded metrics and operational visibility | Ephemeral storage; no cloud alerts |

Health, readiness, latency and model accuracy are distinct signals. A healthy process may return inaccurate predictions. Model performance requires observed labels; feature drift does not establish accuracy degradation or causality.
