from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

from src.features.engineering import (
    build_features,
    build_target,
    FEATURE_COLUMNS
)

from src.data.validation import validate_deliveries
from src.data.simulator import load_config


def evaluate(y_true, y_pred):
    errors = np.abs(
        np.asarray(y_true)
        - np.asarray(y_pred)
    )

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),
        "p90_error": float(
            np.percentile(errors, 90)
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        )
    }


def heuristic_predict(X, config):
    speed = config["delivery"]["average_speed_kmh"]
    handoff = config["delivery"]["average_handoff_minutes"]

    assignment = (
        2 + 4 * np.maximum(
            0,
            X["supply_pressure"] - 1
        )
    )

    collect = (
        X["estimated_collect_distance_km"]
        / speed * 60
        * X["traffic_index"]
    )

    deliver = (
        X["delivery_distance_km"]
        / speed * 60
        * X["traffic_index"]
    )

    pickup = np.maximum(
        X["estimated_prep_minutes"],
        assignment + collect
    )

    return pickup + deliver + handoff


def main():
    df = pd.read_parquet(
        "data/raw/deliveries.parquet"
    )

    validation = validate_deliveries(df)

    if not validation["passed"]:
        raise ValueError(validation["errors"])

    config = load_config(
        "configs/simulation.yaml"
    )

    df = df.sort_values(
        "order_timestamp"
    ).reset_index(drop=True)

    # Chronological train / validation / test
    n = len(df)

    train_end = int(n * 0.7)
    validation_end = int(n * 0.85)

    train = df.iloc[:train_end]
    validation_df = df.iloc[
        train_end:validation_end
    ]
    test = df.iloc[validation_end:]

    X_train = build_features(train)
    y_train = build_target(train)

    X_val = build_features(validation_df)
    y_val = build_target(validation_df)

    X_test = build_features(test)
    y_test = build_target(test)

    print("Dataset splits:")
    print("Train:", len(train))
    print("Validation:", len(validation_df))
    print("Test:", len(test))

    results = {}
    candidates = {}

    # 1. Naive baseline
    median = float(y_train.median())

    predictions = np.full(
        len(y_val),
        median
    )

    results["historical_median"] = evaluate(
        y_val,
        predictions
    )

    # 2. Domain heuristic
    results["logistics_heuristic"] = evaluate(
        y_val,
        heuristic_predict(X_val, config)
    )

    # 3. ML models
    models = {
        "linear_regression": LinearRegression(),

        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=42,
            n_jobs=4
        ),

        "xgboost": XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4
        )
    }

    for name, model in models.items():
        print(f"\nTraining: {name}")

        start = time.perf_counter()

        model.fit(X_train, y_train)

        elapsed = time.perf_counter() - start

        predictions = model.predict(X_val)

        results[name] = evaluate(
            y_val,
            predictions
        )

        results[name]["training_seconds"] = elapsed

        candidates[name] = model

    comparison = (
        pd.DataFrame(results)
        .T.sort_values("mae")
    )

    print("\nValidation results:")
    print(comparison.round(3))

    # Select best ML candidate on validation data.
    best_name = min(
        candidates,
        key=lambda name: results[name]["mae"]
    )

    best_model = candidates[best_name]

    # Refit on train + validation after selection.
    development = pd.concat(
        [train, validation_df]
    )

    best_model.fit(
        build_features(development),
        build_target(development)
    )

    test_predictions = best_model.predict(X_test)

    test_results = {
        "selected_model": best_name,
        "ml_model": evaluate(
            y_test,
            test_predictions
        ),
        "historical_median": evaluate(
            y_test,
            np.full(
                len(y_test),
                build_target(development).median()
            )
        ),
        "logistics_heuristic": evaluate(
            y_test,
            heuristic_predict(X_test, config)
        )
    }

    print("\nFinal held-out test results:")
    print(json.dumps(test_results, indent=2))

    output = Path("artifacts")
    output.mkdir(exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "model_version": "1.0.0",
            "features": FEATURE_COLUMNS,
            "test_metrics": test_results
        },
        output / "eta_model.joblib"
    )

    with open(
        output / "evaluation.json", "w"
    ) as file:
        json.dump(
            {
                "validation": results,
                "test": test_results
            },
            file,
            indent=2
        )

    print("\nSaved model to artifacts/eta_model.joblib")


if __name__ == "__main__":
    main()
