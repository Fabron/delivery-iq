import argparse
import json
import math

from pathlib import Path

from src.models.predict import ETAPredictor
from src.features.engineering import FEATURE_COLUMNS


def evaluate_quality(metrics, thresholds):
    model = metrics["ml_model"]
    heuristic = metrics["logistics_heuristic"]

    checks = []

    def check(name, actual, threshold, direction):
        actual = float(actual)
        threshold = float(threshold)

        passed = math.isfinite(actual) and (
            actual <= threshold
            if direction == "max"
            else actual >= threshold
        )

        checks.append({
            "name": name,
            "actual": actual,
            "threshold": threshold,
            "direction": direction,
            "passed": passed
        })

    check(
        "mae",
        model["mae"],
        thresholds["max_mae"],
        "max"
    )

    check(
        "rmse",
        model["rmse"],
        thresholds["max_rmse"],
        "max"
    )

    check(
        "p90_error",
        model["p90_error"],
        thresholds["max_p90_error"],
        "max"
    )

    check(
        "r2",
        model["r2"],
        thresholds["min_r2"],
        "min"
    )

    heuristic_mae = float(heuristic["mae"])

    if not math.isfinite(heuristic_mae) or heuristic_mae <= 0:
        raise ValueError("Invalid heuristic MAE")

    improvement = (
        1 - model["mae"] / heuristic_mae
    ) * 100

    check(
        "heuristic_improvement_pct",
        improvement,
        thresholds["min_heuristic_improvement_pct"],
        "min"
    )

    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="artifacts/eta_model.joblib"
    )

    parser.add_argument(
        "--config",
        default="configs/model_quality.json"
    )

    args = parser.parse_args()

    predictor = ETAPredictor(args.model)

    thresholds = json.loads(
        Path(args.config).read_text()
    )

    report = evaluate_quality(
        predictor.test_metrics,
        thresholds
    )

    report["feature_contract_passed"] = (
        predictor.features == FEATURE_COLUMNS
    )

    report["passed"] = (
        report["passed"]
        and report["feature_contract_passed"]
    )

    print("\nDeliveryIQ Model Quality Gate")
    print("=" * 60)

    for result in report["checks"]:
        status = "PASS" if result["passed"] else "FAIL"

        print(
            f'{status:5} '
            f'{result["name"]:30} '
            f'{result["actual"]:.4f}'
        )

    output = Path("artifacts/quality_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2, allow_nan=False)
        + "\n"
    )

    if not report["passed"]:
        raise SystemExit("Model quality gate FAILED")

    print("\nModel quality gate PASSED")


if __name__ == "__main__":
    main()
