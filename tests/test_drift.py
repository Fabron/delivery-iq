import numpy as np
import pytest

from src.monitoring.drift import (
    population_stability_index,
    compare_distributions,
    drift_status,
    performance_metrics
)


def test_identical_distributions():
    data = np.arange(1000)

    psi = population_stability_index(
        data, data
    )

    assert psi == pytest.approx(0)


def test_shifted_distribution():
    rng = np.random.default_rng(42)

    reference = rng.normal(0, 1, 5000)
    current = rng.normal(2, 1, 5000)

    result = compare_distributions(
        reference, current
    )

    assert result["psi"] > 0.25
    assert result["status"] == "significant"


def test_ks_identical():
    data = np.arange(100)

    result = compare_distributions(
        data, data
    )

    assert result["ks_statistic"] == 0


def test_drift_thresholds():
    assert drift_status(0.05) == "stable"
    assert drift_status(0.15) == "moderate"
    assert drift_status(0.30) == "significant"


def test_perfect_predictions():
    data = [10, 20, 30]

    result = performance_metrics(
        data, data
    )

    assert result["mae"] == 0
    assert result["rmse"] == 0
    assert result["bias"] == 0


def test_prediction_bias():
    result = performance_metrics(
        [10, 20, 30],
        [15, 25, 35]
    )

    assert result["bias"] == 5
    assert result["mae"] == 5


def test_invalid_data():
    with pytest.raises(ValueError):
        population_stability_index(
            [1, 2, np.nan],
            [1, 2, 3]
        )


def test_mismatched_predictions():
    with pytest.raises(ValueError):
        performance_metrics(
            [1, 2],
            [1, 2, 3]
        )


def test_extreme_distribution_shift():
    reference = np.arange(100)
    current = np.arange(1000, 1100)

    result = compare_distributions(
        reference, current
    )

    assert np.isfinite(result["psi"])
    assert result["status"] == "significant"
