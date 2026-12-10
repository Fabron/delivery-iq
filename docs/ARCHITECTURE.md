# How DeliveryIQ is designed

This document explains how data moves through DeliveryIQ, why the code is split into separate parts, and what I gained or gave up with each design choice.

## From simulated orders to predictions

The simulator generates delivery orders with demand, available couriers, estimated preparation time, traffic and travel distances. It treats restaurant preparation and courier travel to the restaurant as work that can happen at the same time: pickup happens when **both** are ready. The total simulated delivery time adds travel to the customer and handoff after pickup.

Only values that could plausibly be known when a customer places an order go into the prediction. Actual delivery and preparation times are outcomes used to train or evaluate the model—not inputs available ahead of time. Using those actual outcomes as inputs would give the model information it could not have in practice. This is called **target leakage**.

The same feature-building function is used while training and serving predictions. It builds nine ordered inputs, including **supply pressure** (order demand divided by available couriers). This helps prevent the model from seeing differently calculated inputs when it is deployed.

The model is selected using an earlier validation period and evaluated on later held-out orders. When the FastAPI server starts, it loads the saved model once for that process. Incoming prediction requests reuse the model; they do not start training again. Pydantic checks that requests contain valid values before they reach prediction code. The readiness endpoint indicates whether the model loaded successfully.

## How a version gets deployed

```mermaid
flowchart LR
  A[Code on GitHub] --> B[CI: build, train and test]
  A --> C[Manual deployment workflow]
  C --> D[Short-lived GCP authentication through WIF]
  D --> E[Store Docker image in Artifact Registry]
  E --> F[Deploy new Cloud Run version with no traffic]
  F --> G[Run API checks]
  G --> H[Send live traffic to new version]
  H --> I[Verify; attempt to switch back if needed]
  J[Local Docker image] --> K[Kind and Helm]
  K --> L[Local Kubernetes service and autoscaling]
  K --> M[Prometheus and Grafana]
```

**Continuous integration (CI)** runs automated checks when code changes. **Continuous deployment (CD)** is a separate, manually triggered workflow here. The deployment builds the model and image again, tests a new Cloud Run version before switching traffic, and can attempt to restore the previous traffic split if verification fails.

An important limitation: **CI and CD train separately**. Passing CI does not mean CD deploys the exact binary created by the CI run. The Git commit identifies the source code; the model file checksum identifies the saved model; a container image digest gives a stronger identity than a reusable image tag. The model manifest records these details, but it is not a hosted model registry or a digital signature.

## Why I made these choices

| Decision | Why I chose it | What to watch out for |
|---|---|---|
| Generate synthetic data | I can share and reproduce the project without accessing private delivery data. | Results are only as realistic as the simulator. |
| Split training and test data by time | Later orders give a more realistic check than randomly mixing all periods. | Repeatedly inspecting the same test period can bias future decisions. |
| Compare XGBoost with simpler methods | A complex model should earn its place by outperforming reasonable alternatives. | Its improvement over the delivery-based heuristic is small on this data. |
| Use a smaller set of serving packages | The live API doesn't need every tool used to generate data, train models or make charts. | Training and serving environments still need compatible model dependencies. |
| Reuse the feature-building code | Inputs should mean the same thing during training and live prediction. | Changing features may require retraining and updating stored model metadata. |
| Use Kind and Helm locally | I could practise deploying replicas, checking health and experimenting with scaling. | A laptop cluster is not the same as managed production Kubernetes. |
| Host the public demo on Cloud Run | Google manages HTTPS, deployment versions and scaling infrastructure. | Cold starts, quotas and cloud costs still matter. |
| Authenticate using Workload Identity Federation (WIF) | GitHub can obtain short-lived cloud credentials instead of storing a long-lived service-account key. | Cloud permissions and trust rules still need careful setup. |
| Save monitoring reports offline | It keeps the public demonstration simple and inexpensive. | It cannot automatically detect changes in actual live predictions. |
| Add model quality checks | The build can stop if a model misses minimum evaluation requirements. | These thresholds are demonstration rules, not validated business targets. |
| Collect local Prometheus metrics | I can inspect request volume, response times and errors. | Local storage is temporary; there are no production cloud alerts. |

## Three different questions to keep separate

- **Is the server running?** Check the health endpoint.
- **Can it serve predictions?** Check readiness: did the saved model load?
- **Are its predictions good?** Compare predictions with known outcomes using measures such as mean absolute error and bias.

Likewise, slower responses are an application-performance problem, while inaccurate predictions are a model-performance problem. Changes in the distribution of inputs (often called **feature drift**) may be worth investigating, but they do not prove that accuracy has decreased or that any real-world change caused it.
