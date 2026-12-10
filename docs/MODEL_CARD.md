# DeliveryIQ ETA model: purpose, results and limits

## What the model is for

DeliveryIQ predicts total delivery time, in minutes, using information that might be available when an order is placed. It is a **learning project trained on synthetic orders**. The outputs are not suitable for customer delivery promises, real courier assignment decisions or commercial use without validation using real data.

## What goes into a prediction

The request includes eight fields:

- `hour_of_day` and `day_of_week` (Monday is 0)
- `order_demand` and `available_couriers`
- `traffic_index`
- `estimated_prep_minutes`
- `estimated_collect_distance_km` and `delivery_distance_km`

The application derives a ninth feature, `supply_pressure`, by dividing demand by available couriers. The model never receives actual preparation or delivery durations as prediction-time inputs, because those outcomes are unknown when the ETA is requested.

## How it was trained and evaluated

I generated **100,000 synthetic orders** and sorted them in time order. The first 70% were used for training, the next 15% for comparing models, and the last 15% for a held-out test. I compared linear regression, random forest and XGBoost, chose the model with the lowest validation mean absolute error, and trained that choice again using the first 85% of orders.

The held-out XGBoost result was **2.725 minutes MAE**, **3.427 RMSE**, **5.644 minutes at the 90th percentile of absolute error**, and **R² of 0.859**. A historical Linux training run reported **2.723 minutes MAE**. The delivery-based heuristic had an MAE of **2.825 minutes**, so the improvement is modest and specific to the simulator.

**What these terms mean:** MAE is the average number of minutes a prediction misses by, ignoring whether it is high or low. RMSE is another error measure that puts more weight on large mistakes. The 90th-percentile absolute error describes a boundary that 90% of absolute errors fall at or below. R² describes how much variation in the outcome is explained relative to predicting its average.

## Minimum requirements before deployment

The automated model check requires:

| Check | Requirement |
|---|---:|
| Mean absolute error (MAE) | At most 3 minutes |
| Root mean squared error (RMSE) | At most 4 minutes |
| 90th-percentile absolute error | At most 7 minutes |
| R² | At least 0.8 |
| Improvement over the delivery heuristic | At least 1% lower MAE |
| Input features | Must match the saved model's expected feature list |

These are example **quality gates**: checks that can stop a build when a model does not meet the rules. They are not performance guarantees or service-level agreements for a real delivery business.

## What happens when conditions change?

I ran offline experiments using a fresh simulated reference sample and five scenarios: normal operation, a courier shortage, heavy traffic, unexpected restaurant preparation delays, and a combination of disruptions. By default, each scenario contains 5,000 orders.

The reports compare input distributions using **Population Stability Index (PSI)** and a **two-sample Kolmogorov–Smirnov test (KS)**. In plain language, these help show whether the values going into the model have changed. They also measure MAE, RMSE, bias (whether the model tends to predict too high or low) and large errors against the simulated outcomes.

A useful example is a restaurant taking longer than expected to prepare an order. The actual delivery time may rise even if the estimated preparation-time input remains unchanged. That means the model can become less accurate **without an obvious change in its input data**. This is one reason to monitor real outcomes, not just request values.

PSI reference thresholds of 0.10 and 0.25 are rules of thumb. KS significance values depend on the sample size and data characteristics. The reference is a newly generated synthetic sample, **not** the original training distribution. These scenarios are offline tests; they do not measure the causal effect of real-world interventions or provide live drift monitoring.

## Tracking which model is running

The `/model/manifest` endpoint reports information such as the model name and version, source-code commit, file hashes and dependency details. A **hash** is a file fingerprint useful for checking whether two artifacts are identical. It is not a digital signature. The model's version, the application release and the exact saved model file are related but separate identifiers.

The model is saved with `joblib`. Because loading a `joblib` file can execute code, only trusted files should be loaded.

## Limits worth knowing

The simulator generates conditions for individual orders instead of simulating a fully shared, evolving marketplace. There are no real delivery labels, market-by-market accuracy checks, prediction intervals, fairness evaluation or live feedback loops. The same held-out synthetic test split has been used repeatedly during project development, and the model has not been independently validated against real deliveries.
