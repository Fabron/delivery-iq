# Model card — DeliveryIQ ETA

**Intended use:** educational prediction of total delivery minutes at order placement, using synthetic marketplace data. Not intended for customer promises, dispatch decisions or commercial use without external validation.

**Inputs:** hour_of_day, day_of_week (Monday=0), order_demand, available_couriers, traffic_index, estimated_prep_minutes, estimated_collect_distance_km, delivery_distance_km; supply_pressure is derived as demand/couriers. Actual preparation, assignment, travel and delivery duration are not available at placement.

**Training:** 100,000 simulated orders, chronological 70/15/15 split; choose among linear regression, random forest and XGBoost by validation MAE; refit on 85%; compare on held-out 15% against median and logistics heuristic. Historical local XGBoost MAE 2.725, RMSE 3.427, P90 absolute error 5.644 minutes, R² 0.859. Linux retraining recorded MAE 2.723. These are historical results.

**Acceptance gates:** MAE ≤3, RMSE ≤4, P90 absolute error ≤7 minutes, R² ≥0.8 and ≥1% MAE improvement over heuristic; feature contract must match. Thresholds are demonstration policy, not business SLAs.

**Robustness:** independent normal synthetic reference and five scenarios (normal, courier shortage, traffic disruption, restaurant disruption, combined). Each uses 5,000 orders by default. PSI and KS describe distribution changes, while MAE, RMSE, signed bias (predicted minus actual) and P90 describe accuracy. Restaurant delays change actual prep without changing estimated prep; input monitoring alone may miss this degradation. PSI cutoffs 0.10/0.25 are heuristics; KS p-values are sensitive to sample size and ties. Reference is a fresh simulated sample, not the training distribution. The report is offline, not live. Scenario results are not causal estimates of real interventions.

**Provenance:** `/model/manifest` reports model name/version, artifact hash, source commit, config and report hashes and dependency metadata. A hash is not a signature. Only load trusted joblib artifacts. Model logical version is separate from application release and exact artifact identity.

**Limitations:** simplified independent per-order conditions; no real labels, calibration by market, prediction intervals, fairness evaluation or production feedback loop. No independent external validation. Model gates are evaluated on a reused synthetic test split.
