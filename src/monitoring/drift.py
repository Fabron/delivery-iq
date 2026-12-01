import numpy as np

from scipy.stats import ks_2samp


def validate_array(values):
    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError("Expected one-dimensional data")

    if len(values) == 0:
        raise ValueError("Empty input")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values detected")

    return values


def population_stability_index(
    reference,
    current,
    bins=10,
    epsilon=1e-6
):
    reference = validate_array(reference)
    current = validate_array(current)

    quantiles = np.linspace(0, 1, bins + 1)

    internal_edges = np.unique(
        np.quantile(reference, quantiles)[1:-1]
    )

    edges = np.concatenate([
        [-np.inf],
        internal_edges,
        [np.inf]
    ])

    reference_counts = np.histogram(
        reference, bins=edges
    )[0]

    current_counts = np.histogram(
        current, bins=edges
    )[0]

    reference_pct = reference_counts + epsilon
    current_pct = current_counts + epsilon

    reference_pct /= reference_pct.sum()
    current_pct /= current_pct.sum()

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def drift_status(psi):
    if psi >= 0.25:
        return "significant"

    if psi >= 0.10:
        return "moderate"

    return "stable"


def compare_distributions(reference, current):
    reference = validate_array(reference)
    current = validate_array(current)

    psi = population_stability_index(
        reference,
        current
    )

    ks = ks_2samp(reference, current)

    return {
        "psi": psi,
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "status": drift_status(psi),
        "reference_count": len(reference),
        "current_count": len(current),
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean()),
        "reference_std": float(reference.std()),
        "current_std": float(current.std())
    }


def performance_metrics(actual, predicted):
    actual = validate_array(actual)
    predicted = validate_array(predicted)

    if len(actual) != len(predicted):
        raise ValueError("Array lengths must match")

    errors = predicted - actual

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(errors)),
        "p90_error": float(
            np.percentile(np.abs(errors), 90)
        ),
        "sample_count": len(actual)
    }
