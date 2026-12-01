import numpy as np

from src.data.simulator import (
    load_config,
    simulate_deliveries
)

from src.features.engineering import (
    build_features,
    build_target
)

from src.monitoring.scenarios import (
    SCENARIOS,
    scenario_config,
    run_monitoring
)


def simulate(name, seed=42):
    base = load_config(
        "configs/simulation.yaml"
    )

    config = scenario_config(
        base,
        SCENARIOS[name],
        seed=seed,
        n_orders=1000
    )

    return simulate_deliveries(config)


def test_courier_shortage_reduces_supply():
    normal = simulate("normal")
    shortage = simulate("courier_shortage")

    assert (
        shortage["available_couriers"].mean()
        < normal["available_couriers"].mean()
    )


def test_traffic_disruption_increases_traffic():
    normal = simulate("normal")
    disrupted = simulate("traffic_disruption")

    assert (
        disrupted["traffic_index"].mean()
        > normal["traffic_index"].mean()
    )


def test_restaurant_disruption_preserves_features():
    normal = simulate("normal")
    disrupted = simulate("restaurant_disruption")

    assert build_features(normal).equals(
        build_features(disrupted)
    )


def test_restaurant_disruption_changes_target():
    normal = simulate("normal")
    disrupted = simulate("restaurant_disruption")

    assert (
        build_target(disrupted).mean()
        > build_target(normal).mean()
    )


def test_delivery_lifecycle_preserved():
    df = simulate("combined_disruption")

    expected_eta = (
        df["pickup_minutes"]
        + df["delivery_travel_minutes"]
        + df["handoff_minutes"]
    )

    assert np.allclose(
        df["actual_eta_minutes"],
        expected_eta
    )


def test_monitoring_report():
    report = run_monitoring(n_orders=500)

    assert len(report["scenarios"]) == 5

    for result in report["scenarios"].values():
        assert len(result["feature_drift"]) == 9
        assert result["performance"]["mae"] >= 0
        assert result["performance"]["sample_count"] == 500


def test_base_configuration_not_mutated():
    config = load_config(
        "configs/simulation.yaml"
    )

    original_supply = (
        config["marketplace"]["base_available_couriers"]
    )

    scenario_config(
        config,
        SCENARIOS["courier_shortage"],
        seed=42,
        n_orders=1000
    )

    assert (
        config["marketplace"]["base_available_couriers"]
        == original_supply
    )
