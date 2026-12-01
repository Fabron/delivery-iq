import argparse
import copy
import json

from pathlib import Path

import numpy as np

from src.data.simulator import (
    load_config,
    simulate_deliveries
)

from src.features.engineering import (
    FEATURE_COLUMNS,
    build_features,
    build_target
)

from src.models.predict import ETAPredictor

from src.monitoring.drift import (
    compare_distributions,
    performance_metrics
)


SCENARIOS = {
    "normal": {
        "description": "Normal marketplace conditions",
        "courier_multiplier": 1.0,
        "traffic_shift": 0.0,
        "actual_prep_delay": 0.0
    },
    "courier_shortage": {
        "description": "50% reduction in expected courier supply",
        "courier_multiplier": 0.5,
        "traffic_shift": 0.0,
        "actual_prep_delay": 0.0
    },
    "traffic_disruption": {
        "description": "Increased marketplace traffic",
        "courier_multiplier": 1.0,
        "traffic_shift": 0.4,
        "actual_prep_delay": 0.0
    },
    "restaurant_disruption": {
        "description": "Unobserved eight-minute preparation delay",
        "courier_multiplier": 1.0,
        "traffic_shift": 0.0,
        "actual_prep_delay": 8.0
    },
    "combined_disruption": {
        "description": "Courier, traffic and restaurant disruption",
        "courier_multiplier": 0.5,
        "traffic_shift": 0.4,
        "actual_prep_delay": 8.0
    }
}


def scenario_config(
    base_config,
    scenario,
    seed,
    n_orders
):
    config = copy.deepcopy(base_config)

    config["simulation"]["random_seed"] = seed
    config["simulation"]["n_orders"] = n_orders

    config["marketplace"]["base_available_couriers"] = (
        config["marketplace"]["base_available_couriers"]
        * scenario["courier_multiplier"]
    )

    config["disruptions"] = {
        "traffic_shift": scenario["traffic_shift"],
        "actual_prep_delay": scenario["actual_prep_delay"]
    }

    return config


def batch_predict(predictor, features):
    predictions = np.asarray(
        predictor.model.predict(features),
        dtype=float
    )

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions")

    return np.round(
        np.maximum(0, predictions), 2
    )


def run_monitoring(
    config_path="configs/simulation.yaml",
    model_path="artifacts/eta_model.joblib",
    n_orders=5000
):
    base_config = load_config(config_path)

    predictor = ETAPredictor(model_path)

    reference = simulate_deliveries(
        scenario_config(
            base_config,
            SCENARIOS["normal"],
            seed=1001,
            n_orders=n_orders
        )
    )

    reference_features = build_features(reference)

    reference_actual = build_target(reference)

    reference_predictions = batch_predict(
        predictor,
        reference_features
    )

    reference_performance = performance_metrics(
        reference_actual,
        reference_predictions
    )

    report = {
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "data_source": "synthetic_stress_test",
        "sample_size_per_scenario": n_orders,
        "reference_performance": reference_performance,
        "scenarios": {}
    }

    for name, scenario in SCENARIOS.items():

        current = simulate_deliveries(
            scenario_config(
                base_config,
                scenario,
                seed=2002,
                n_orders=n_orders
            )
        )

        current_features = build_features(current)
        current_actual = build_target(current)

        current_predictions = batch_predict(
            predictor,
            current_features
        )

        feature_drift = {
            feature: compare_distributions(
                reference_features[feature],
                current_features[feature]
            )
            for feature in FEATURE_COLUMNS
        }

        prediction_drift = compare_distributions(
            reference_predictions,
            current_predictions
        )

        target_drift = compare_distributions(
            reference_actual,
            current_actual
        )

        performance = performance_metrics(
            current_actual,
            current_predictions
        )

        baseline_mae = reference_performance["mae"]

        mae_change_pct = (
            (performance["mae"] / baseline_mae - 1)
            * 100
            if baseline_mae > 0
            else None
        )

        significant_features = [
            feature
            for feature, result in feature_drift.items()
            if result["status"] == "significant"
        ]

        report["scenarios"][name] = {
            "description": scenario["description"],
            "interventions": scenario,
            "feature_drift": feature_drift,
            "prediction_drift": prediction_drift,
            "target_drift": target_drift,
            "performance": performance,
            "mae_change_pct": mae_change_pct,
            "significant_features": significant_features
        }

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--output",
        default="artifacts/monitoring_report.json"
    )

    args = parser.parse_args()

    report = run_monitoring(
        n_orders=args.samples
    )

    path = Path(args.output)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(report, indent=2, allow_nan=False)
        + "\n"
    )

    print("\nDeliveryIQ ML Monitoring")
    print("=" * 85)

    print(
        f'{"Scenario":<25}'
        f'{"MAE":>9}'
        f'{"Bias":>9}'
        f'{"MAE Δ%":>12}'
        f'{"Pred. PSI":>12}'
        f'{"Drifted":>10}'
    )

    for name, result in report["scenarios"].items():

        performance = result["performance"]

        change = result["mae_change_pct"]

        change_text = (
            f"{change:>11.1f}%"
            if change is not None
            else f'{"N/A":>12}'
        )

        print(
            f"{name:<25}"
            f'{performance["mae"]:>9.2f}'
            f'{performance["bias"]:>9.2f}'
            f"{change_text}"
            f'{result["prediction_drift"]["psi"]:>12.3f}'
            f'{len(result["significant_features"]):>10}'
        )

    print("\nReport saved to:", path)


if __name__ == "__main__":
    main()
