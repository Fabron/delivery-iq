import argparse
import math
import time

import httpx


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


def smoke_test(base_url):
    base_url = base_url.rstrip("/")

    with httpx.Client(
        base_url=base_url,
        timeout=30
    ) as client:

        for attempt in range(15):
            try:
                response = client.get("/ready")

                if (
                    response.status_code == 200
                    and response.json()["status"] == "ready"
                ):
                    break

            except httpx.RequestError:
                pass

            time.sleep(3)

        else:
            raise RuntimeError("Service failed readiness check")

        print("PASS: Service readiness")

        response = client.get("/health")
        response.raise_for_status()
        print("PASS: Health endpoint")

        response = client.get("/dashboard")
        response.raise_for_status()

        assert "DeliveryIQ" in response.text
        assert response.headers.get(
            "X-Content-Type-Options"
        ) == "nosniff"

        assert response.headers.get(
            "X-Frame-Options"
        ) == "DENY"

        print("PASS: Dashboard and security headers")

        for path in [
            "/static/dashboard.css",
            "/static/dashboard.js"
        ]:
            response = client.get(path)
            response.raise_for_status()

        print("PASS: Frontend assets")

        for path in ["/learn", "/static/learn.css", "/static/learn.js"]:
            response = client.get(path)
            response.raise_for_status()
            if path == "/learn":
                assert "How delivery ETA prediction works" in response.text
        print("PASS: Interactive model guide")

        response = client.get("/model/info")
        response.raise_for_status()

        model = response.json()

        assert model["model_name"]
        assert model["model_version"]
        assert model["training_data"] == "synthetic"

        print("PASS: Model metadata")

        for path in ["/monitoring", "/static/monitoring.css", "/static/monitoring.js"]:
            response = client.get(path)
            response.raise_for_status()
            if path == "/monitoring":
                assert "ML Model Monitoring" in response.text

        response = client.get("/model/monitoring")
        response.raise_for_status()
        report = response.json()
        assert report["data_source"] == "synthetic_stress_test"
        assert set(report["scenarios"]) == {
            "normal", "courier_shortage", "traffic_disruption",
            "restaurant_disruption", "combined_disruption"
        }
        response = client.get("/model/manifest")
        response.raise_for_status()
        manifest = response.json()
        assert manifest["quality_gate_passed"] is True
        for key in ("model_name", "model_version"):
            assert manifest[key] == report[key] == model[key]
        assert len(manifest["artifact_sha256"]) == 64
        assert all(c in "0123456789abcdef" for c in manifest["artifact_sha256"])
        print("PASS: Monitoring and model lineage")


        response = client.post(
            "/predict",
            json=PAYLOAD
        )

        response.raise_for_status()
        prediction = response.json()

        eta = prediction["predicted_eta_minutes"]

        assert math.isfinite(eta)
        assert eta > 0
        assert prediction["model_name"] == model["model_name"]
        assert prediction["model_version"] == model["model_version"]

        print("PASS: Model prediction")
        print(f"Predicted ETA: {eta} minutes")

        response = client.post(
            "/predict",
            json={**PAYLOAD, "available_couriers": 0}
        )

        assert response.status_code == 422
        print("PASS: Invalid input rejected")

        response = client.post(
            "/predict",
            content="x" * 17000,
            headers={"Content-Type": "application/json"}
        )

        assert response.status_code == 413
        print("PASS: Oversized request rejected")

    print("All deployment smoke tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    args = parser.parse_args()

    smoke_test(args.base_url)
