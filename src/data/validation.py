import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "order_id",
    "order_timestamp",
    "zone_id",
    "hour_of_day",
    "day_of_week",
    "order_demand",
    "available_couriers",
    "supply_pressure",
    "traffic_index",
    "estimated_prep_minutes",
    "estimated_collect_distance_km",
    "delivery_distance_km",
    "actual_prep_minutes",
    "assignment_minutes",
    "collect_travel_minutes",
    "courier_wait_minutes",
    "pickup_minutes",
    "delivery_travel_minutes",
    "handoff_minutes",
    "actual_eta_minutes"
]


def validate_deliveries(
    df: pd.DataFrame
) -> dict:
    """Validate synthetic delivery data."""

    errors = []

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        return {
            "passed": False,
            "errors": [f"Missing columns: {missing}"]
        }

    if df.empty:
        errors.append("Dataset is empty")

    if df[REQUIRED_COLUMNS].isna().any().any():
        errors.append("Missing values detected")

    if df["order_id"].duplicated().any():
        errors.append("Duplicate order IDs")

    numeric = df.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        errors.append("Non-finite numeric values")

    if not df["hour_of_day"].between(0, 23).all():
        errors.append("Invalid hour of day")

    if not df["day_of_week"].between(0, 6).all():
        errors.append("Invalid day of week")

    if (df["available_couriers"] <= 0).any():
        errors.append("Invalid courier supply")

    if (df["order_demand"] < 0).any():
        errors.append("Negative order demand")

    duration_columns = [
        "actual_prep_minutes",
        "assignment_minutes",
        "collect_travel_minutes",
        "courier_wait_minutes",
        "pickup_minutes",
        "delivery_travel_minutes",
        "handoff_minutes",
        "actual_eta_minutes"
    ]

    if (df[duration_columns] < 0).any().any():
        errors.append("Negative duration detected")

    if (df["actual_eta_minutes"] <= 0).any():
        errors.append("Non-positive ETA")

    expected_pickup = np.maximum(
        df["actual_prep_minutes"],
        df["assignment_minutes"]
        + df["collect_travel_minutes"]
    )

    if not np.allclose(
        df["pickup_minutes"],
        expected_pickup
    ):
        errors.append("Pickup calculation inconsistent")

    expected_eta = (
        df["pickup_minutes"]
        + df["delivery_travel_minutes"]
        + df["handoff_minutes"]
    )

    if not np.allclose(
        df["actual_eta_minutes"],
        expected_eta
    ):
        errors.append("ETA calculation inconsistent")

    expected_pressure = (
        df["order_demand"]
        / df["available_couriers"]
    )

    if not np.allclose(
        df["supply_pressure"],
        expected_pressure
    ):
        errors.append("Supply pressure inconsistent")

    return {
        "passed": len(errors) == 0,
        "rows": len(df),
        "errors": errors
    }


if __name__ == "__main__":
    df = pd.read_parquet(
        "data/raw/deliveries.parquet"
    )

    result = validate_deliveries(df)

    print(result)

    if not result["passed"]:
        raise SystemExit(1)
