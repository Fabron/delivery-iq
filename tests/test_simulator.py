import numpy as np
import pandas as pd
import pytest

from src.data.simulator import (
    load_config,
    simulate_deliveries
)

from src.data.validation import (
    validate_deliveries
)


@pytest.fixture
def config():
    cfg = load_config(
        "configs/simulation.yaml"
    )

    cfg["simulation"]["n_orders"] = 1000

    return cfg


@pytest.fixture
def deliveries(config):
    return simulate_deliveries(config)


def test_correct_row_count(deliveries):
    assert len(deliveries) == 1000


def test_unique_order_ids(deliveries):
    assert deliveries["order_id"].is_unique


def test_no_missing_values(deliveries):
    assert not deliveries.isna().any().any()


def test_positive_eta(deliveries):
    assert (
        deliveries["actual_eta_minutes"] > 0
    ).all()


def test_positive_courier_supply(deliveries):
    assert (
        deliveries["available_couriers"] > 0
    ).all()


def test_reproducibility(config):
    first = simulate_deliveries(config)
    second = simulate_deliveries(config)

    pd.testing.assert_frame_equal(
        first,
        second
    )


def test_pickup_calculation(deliveries):
    expected = np.maximum(
        deliveries["actual_prep_minutes"],
        deliveries["assignment_minutes"]
        + deliveries["collect_travel_minutes"]
    )

    np.testing.assert_allclose(
        deliveries["pickup_minutes"],
        expected
    )


def test_eta_calculation(deliveries):
    expected = (
        deliveries["pickup_minutes"]
        + deliveries["delivery_travel_minutes"]
        + deliveries["handoff_minutes"]
    )

    np.testing.assert_allclose(
        deliveries["actual_eta_minutes"],
        expected
    )


def test_valid_dataset_passes(deliveries):
    result = validate_deliveries(deliveries)

    assert result["passed"] is True


def test_negative_eta_is_rejected(deliveries):
    invalid = deliveries.copy()

    invalid.loc[0, "actual_eta_minutes"] = -10

    result = validate_deliveries(invalid)

    assert result["passed"] is False


def test_missing_column_is_rejected(deliveries):
    invalid = deliveries.drop(
        columns=["order_id"]
    )

    result = validate_deliveries(invalid)

    assert result["passed"] is False


def test_duplicate_order_is_rejected(deliveries):
    invalid = deliveries.copy()

    invalid.loc[0, "order_id"] = (
        invalid.loc[1, "order_id"]
    )

    result = validate_deliveries(invalid)

    assert result["passed"] is False
