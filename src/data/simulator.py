from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str) -> dict:
    """Load simulation settings from a YAML file."""

    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def simulate_deliveries(config: dict) -> pd.DataFrame:
    """Generate a reproducible synthetic delivery dataset."""

    settings = config["simulation"]
    marketplace = config["marketplace"]
    restaurant = config["restaurant"]
    delivery = config["delivery"]

    disruptions = config.get("disruptions", {})

    traffic_shift = float(
        disruptions.get("traffic_shift", 0.0)
    )

    prep_delay = float(
        disruptions.get("actual_prep_delay", 0.0)
    )

    n = settings["n_orders"]

    rng = np.random.default_rng(
        settings["random_seed"]
    )

    # ------------------------------
    # 1. Order placement information
    # ------------------------------

    timestamps = pd.Timestamp(
        settings["start_date"]
    ) + pd.to_timedelta(
        rng.integers(
            0,
            settings["n_days"] * 24 * 60,
            size=n
        ),
        unit="min"
    )

    hour = timestamps.hour.to_numpy()
    day = timestamps.day_of_week.to_numpy()

    zone_id = rng.integers(
        1,
        settings["n_zones"] + 1,
        size=n
    )

    peak = (
        ((hour >= 11) & (hour <= 14))
        | ((hour >= 17) & (hour <= 21))
    )

    # ------------------------------
    # 2. Marketplace conditions
    # ------------------------------

    expected_demand = (
        marketplace["base_hourly_demand"]
        * np.where(
            peak,
            marketplace["peak_demand_multiplier"],
            1.0
        )
    )

    demand = rng.poisson(expected_demand)

    couriers = np.maximum(
        1,
        rng.poisson(
            marketplace["base_available_couriers"],
            size=n
        )
    )

    supply_pressure = demand / couriers

    traffic = np.clip(
        rng.normal(1.0 + 0.25 * peak + traffic_shift, 0.15, n),
        0.6,
        2.0
    )

    # ------------------------------
    # 3. Restaurant preparation
    # ------------------------------

    estimated_prep = np.clip(
        rng.normal(
            restaurant["average_prep_minutes"],
            4,
            n
        ),
        restaurant["min_prep_minutes"],
        restaurant["max_prep_minutes"]
    )

    actual_prep = np.clip(
        estimated_prep
        + rng.normal(0, 3, n)
        + np.maximum(0, supply_pressure - 1)
        + prep_delay,
        1,
        60
    )

    # ------------------------------
    # 4. Courier assignment
    # ------------------------------

    assignment_time = np.maximum(
        0.1,
        2
        + 4 * np.maximum(0, supply_pressure - 1)
        + rng.normal(0, 1.5, n)
    )

    # ------------------------------
    # 5. Travel distances
    # ------------------------------

    collect_distance = np.clip(
        rng.gamma(2, 0.8, n),
        0.2,
        8
    )

    deliver_distance = np.clip(
        rng.gamma(2.5, 1.5, n),
        delivery["min_distance_km"],
        delivery["max_distance_km"]
    )

    speed = delivery["average_speed_kmh"]

    collect_travel = np.maximum(
        0.5,
        collect_distance / speed * 60 * traffic
        + rng.normal(0, 1, n)
    )

    deliver_travel = np.maximum(
        0.5,
        deliver_distance / speed * 60 * traffic
        + rng.normal(0, 2, n)
    )

    # ------------------------------
    # 6. Delivery lifecycle
    # ------------------------------

    courier_arrival = (
        assignment_time + collect_travel
    )

    pickup_time = np.maximum(
        actual_prep,
        courier_arrival
    )

    courier_wait = np.maximum(
        0,
        actual_prep - courier_arrival
    )

    handoff = np.maximum(
        0.5,
        rng.normal(
            delivery["average_handoff_minutes"],
            0.5,
            n
        )
    )

    actual_eta = (
        pickup_time
        + deliver_travel
        + handoff
    )

    # ------------------------------
    # 7. Construct dataset
    # ------------------------------

    df = pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "order_timestamp": timestamps,
        "zone_id": zone_id,
        "hour_of_day": hour,
        "day_of_week": day,
        "is_peak": peak.astype(int),
        "order_demand": demand,
        "available_couriers": couriers,
        "supply_pressure": supply_pressure,
        "traffic_index": traffic,
        "estimated_prep_minutes": estimated_prep,
        "estimated_collect_distance_km": collect_distance,
        "delivery_distance_km": deliver_distance,

        # Realized outcomes:
        # These must not be used as model inputs.
        "actual_prep_minutes": actual_prep,
        "assignment_minutes": assignment_time,
        "collect_travel_minutes": collect_travel,
        "courier_wait_minutes": courier_wait,
        "pickup_minutes": pickup_time,
        "delivery_travel_minutes": deliver_travel,
        "handoff_minutes": handoff,

        # Prediction target
        "actual_eta_minutes": actual_eta
    })

    return df.sort_values(
        "order_timestamp"
    ).reset_index(drop=True)


def main():
    config = load_config(
        "configs/simulation.yaml"
    )

    df = simulate_deliveries(config)

    output_path = Path(
        config["output"]["path"]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_parquet(output_path, index=False)

    print(f"Generated {len(df):,} orders")
    print(f"Saved to: {output_path}")
    print(f"Dataset shape: {df.shape}")

    print("\nETA summary:")
    print(df["actual_eta_minutes"].describe())

    print("\nSample orders:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
