import copy

import pytest

from src.models.quality_gate import evaluate_quality


THRESHOLDS = {
    "max_mae": 3.0,
    "max_rmse": 4.0,
    "max_p90_error": 7.0,
    "min_r2": 0.8,
    "min_heuristic_improvement_pct": 1.0
}


GOOD_METRICS = {
    "ml_model": {
        "mae": 2.7,
        "rmse": 3.4,
        "p90_error": 5.6,
        "r2": 0.86
    },
    "logistics_heuristic": {
        "mae": 2.9
    }
}


def test_good_model_passes():
    report = evaluate_quality(
        GOOD_METRICS,
        THRESHOLDS
    )

    assert report["passed"]


@pytest.mark.parametrize(
    "metric,value",
    [
        ("mae", 10.0),
        ("rmse", 10.0),
        ("p90_error", 10.0),
        ("r2", 0.2),
        ("mae", float("nan"))
    ]
)
def test_bad_model_fails(metric, value):
    metrics = copy.deepcopy(GOOD_METRICS)

    metrics["ml_model"][metric] = value

    report = evaluate_quality(
        metrics,
        THRESHOLDS
    )

    assert not report["passed"]


def test_model_must_beat_heuristic():
    metrics = copy.deepcopy(GOOD_METRICS)

    metrics["logistics_heuristic"]["mae"] = 2.5

    report = evaluate_quality(
        metrics,
        THRESHOLDS
    )

    assert not report["passed"]


def test_invalid_baseline_rejected():
    metrics = copy.deepcopy(GOOD_METRICS)

    metrics["logistics_heuristic"]["mae"] = 0

    with pytest.raises(ValueError):
        evaluate_quality(
            metrics,
            THRESHOLDS
        )
