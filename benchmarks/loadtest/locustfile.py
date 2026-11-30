import random
import math

from locust import HttpUser, task, between


class DeliveryIQUser(HttpUser):

    wait_time = between(0.01, 0.05)

    @task
    def predict_eta(self):

        payload = {
            "hour_of_day": random.randint(8, 23),
            "day_of_week": random.randint(0, 6),
            "order_demand": random.randint(30, 180),
            "available_couriers": random.randint(20, 100),
            "traffic_index": round(
                random.uniform(0.8, 1.6), 2
            ),
            "estimated_prep_minutes": random.randint(8, 30),
            "estimated_collect_distance_km": round(
                random.uniform(0.5, 5), 2
            ),
            "delivery_distance_km": round(
                random.uniform(1, 10), 2
            )
        }

        with self.client.post(
            "/predict",
            json=payload,
            catch_response=True,
            timeout=10
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                result = response.json()
                eta = result["predicted_eta_minutes"]

                if not math.isfinite(eta) or eta <= 0:
                    response.failure("Invalid ETA")
                else:
                    response.success()

            except (KeyError, ValueError, TypeError):
                response.failure("Invalid response")
