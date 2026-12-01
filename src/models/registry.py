import hashlib
import json
import subprocess

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from src.models.predict import ETAPredictor


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()


def create_manifest():
    model_path = Path("artifacts/eta_model.joblib")
    config_path = Path("configs/simulation.yaml")
    quality_path = Path("artifacts/quality_report.json")
    monitoring_path = Path("artifacts/monitoring_report.json")

    predictor = ETAPredictor(str(model_path))

    quality = json.loads(
        quality_path.read_text()
    )

    if not quality["passed"]:
        raise RuntimeError(
            "Cannot register model that failed quality gates"
        )

    monitoring = json.loads(
        monitoring_path.read_text()
    )

    if (
        monitoring["model_name"] != predictor.model_name
        or monitoring["model_version"] != predictor.model_version
    ):
        raise ValueError("Monitoring report model mismatch")

    digest = sha256_file(model_path)

    return {
        "artifact_id": f"{predictor.model_name}-{digest[:12]}",
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "artifact_sha256": digest,
        "artifact_size_bytes": model_path.stat().st_size,
        "git_commit": git_commit(),
        "registered_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_data": "synthetic",
        "simulation_config_sha256": sha256_file(config_path),
        "quality_report_sha256": sha256_file(quality_path),
        "monitoring_report_sha256": sha256_file(monitoring_path),
        "features": predictor.features,
        "test_metrics": predictor.test_metrics,
        "quality_gate_passed": True,
        "dependencies": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "joblib"
            ]
        }
    }


def main():
    manifest = create_manifest()

    path = Path("artifacts/model_manifest.json")

    path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False)
        + "\n"
    )

    print(json.dumps(manifest, indent=2))
    print("\nModel manifest created:", path)


if __name__ == "__main__":
    main()
