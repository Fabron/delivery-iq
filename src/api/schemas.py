from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)

    order_demand: int = Field(
        ge=0, le=10000
    )

    available_couriers: int = Field(
        gt=0, le=10000
    )

    traffic_index: float = Field(
        ge=0.6, le=2.0
    )

    estimated_prep_minutes: float = Field(
        ge=5, le=45
    )

    estimated_collect_distance_km: float = Field(
        ge=0.2, le=8
    )

    delivery_distance_km: float = Field(
        ge=0.5, le=15
    )


class PredictionResponse(BaseModel):

    predicted_eta_minutes: float
    model_name: str
    model_version: str
    inference_time_ms: float
    request_id: str
