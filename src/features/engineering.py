import pandas as pd


TARGET = "actual_eta_minutes"

FEATURE_COLUMNS = [
    "hour_of_day",
    "day_of_week",
    "order_demand",
    "available_couriers",
    "traffic_index",
    "estimated_prep_minutes",
    "estimated_collect_distance_km",
    "delivery_distance_km",
    "supply_pressure"
]


def build_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Construct prediction-time features."""

    features = df.copy()

    if (features["available_couriers"] <= 0).any():
        raise ValueError(
            "Courier supply must be positive"
        )

    features["supply_pressure"] = (
        features["order_demand"]
        / features["available_couriers"]
    )

    return features[FEATURE_COLUMNS]


def build_target(
    df: pd.DataFrame
) -> pd.Series:
    return df[TARGET]
