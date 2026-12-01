import json
import os

from pathlib import Path

from fastapi import APIRouter, HTTPException


router = APIRouter()


@router.get("/model/manifest")
def model_manifest():
    path = Path(
        os.getenv(
            "MODEL_MANIFEST_PATH",
            "artifacts/model_manifest.json"
        )
    )

    try:
        return json.loads(path.read_text())

    except (OSError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Model manifest unavailable"
        )
