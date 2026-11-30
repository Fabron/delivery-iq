import argparse
import time
import json
from pathlib import Path

import httpx
import numpy as np


PAYLOAD = {
    "hour_of_day": 18,
    "day_of_week": 4,
    "order_demand": 140,
    "available_couriers": 55,
    "traffic_index": 1.25,
    "estimated_prep_minutes": 15,
    "estimated_collect_distance_km": 2.5,
    "delivery_distance_km": 4.5
}


def summarize(values):

    if not values:
        return None

    return {
        "mean": round(float(np.mean(values)), 3),
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "p99": round(float(np.percentile(values, 99)), 3),
        "max": round(float(np.max(values)), 3)
    }


def benchmark(url, requests, warmup=20):

    latencies = []
    inference_latencies = []
    predictions = []
    errors = 0

    with httpx.Client(timeout=10) as client:

        # Warm up the service.
        for _ in range(warmup):
            response = client.post(
                f"{url}/predict",
                json=PAYLOAD
            )
            response.raise_for_status()

        benchmark_start = time.perf_counter()

        for _ in range(requests):

            start = time.perf_counter()

            try:
                response = client.post(
                    f"{url}/predict",
                    json=PAYLOAD
                )

                response.raise_for_status()
                body = response.json()

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                latencies.append(elapsed)

                inference_latencies.append(
                    body["inference_time_ms"]
                )

                predictions.append(
                    body["predicted_eta_minutes"]
                )

            except (httpx.HTTPError, ValueError, KeyError):
                errors += 1

        duration = (
            time.perf_counter() - benchmark_start
        )

    return {
        "url": url,
        "total_requests": requests,
        "successful_requests": len(latencies),
        "errors": errors,
        "error_rate": errors / requests,
        "duration_seconds": round(duration, 3),
        "successful_requests_per_second": round(
            len(latencies) / duration, 2
        ),
        "end_to_end_latency_ms": summarize(latencies),
        "inference_latency_ms": summarize(
            inference_latencies
        ),
        "unique_predictions": sorted(set(predictions))
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8001"
    )

    parser.add_argument(
        "--requests",
        type=int,
        default=500
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    if args.requests <= 0:
        parser.error("--requests must be positive")

    results = benchmark(
        args.url,
        args.requests
    )

    print(json.dumps(results, indent=2))

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(
            parents=True, exist_ok=True
        )
        path.write_text(
            json.dumps(results, indent=2)
        )
