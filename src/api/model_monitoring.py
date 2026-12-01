import json
import os

from pathlib import Path

from fastapi import APIRouter, HTTPException


router = APIRouter()


@router.get("/model/monitoring")
def monitoring_report():

    path = Path(
        os.getenv(
            "MONITORING_REPORT_PATH",
            "artifacts/monitoring_report.json"
        )
    )

    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Monitoring report unavailable"
        )

    try:
        with path.open() as file:
            return json.load(file)

    except (OSError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Monitoring report could not be loaded"
        )
