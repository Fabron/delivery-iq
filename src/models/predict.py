from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from src.features.engineering import (
    build_features,
    FEATURE_COLUMNS
)


class ETAPredictor:

    def __init__(self, artifact_path: str):

        path = Path(artifact_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}"
            )

        artifact = joblib.load(path)

        self.model = artifact["model"]
        self.model_name = artifact["model_name"]
        self.model_version = artifact["model_version"]
        self.features = artifact["features"]
        self.test_metrics = artifact["test_metrics"]

        if self.features != FEATURE_COLUMNS:
            raise ValueError(
                "Model and feature contract mismatch"
            )

    def predict(self, data: dict) -> float:

        df = pd.DataFrame([data])

        features = build_features(df)

        prediction = float(
            self.model.predict(features)[0]
        )

        if not np.isfinite(prediction):
            raise ValueError(
                "Non-finite model prediction"
            )

        return round(max(0.0, prediction), 2)

    def info(self) -> dict:

        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "features": self.features,
            "test_metrics": self.test_metrics,
            "training_data": "synthetic"
        }
