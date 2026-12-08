"""The same bounded input contract is used by HTTP, MCP and offline inference."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Version = Literal["v1", "v2"]
FEATURES = ("tenure_months", "monthly_spend", "support_tickets", "usage_minutes", "contract_monthly")


class Instance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure_months: Annotated[int, Field(ge=0, le=120)]
    monthly_spend: Annotated[float, Field(ge=0, le=500)]
    support_tickets: Annotated[int, Field(ge=0, le=20)]
    usage_minutes: Annotated[float, Field(ge=0, le=10000)]
    contract_monthly: bool

    def vector(self) -> list[float]:
        return [float(getattr(self, field)) for field in FEATURES]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_version: Version
    instances: Annotated[list[Instance], Field(min_length=1, max_length=64)]


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    churn_probability: Annotated[float, Field(ge=0, le=1)]
    label: Literal["at_risk", "lower_risk"]


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_version: Version
    model_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    predictions: Annotated[list[Prediction], Field(min_length=1, max_length=64)]


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_version: Version
    model_sha256: str
    task: str
    model_type: str
    feature_order: list[str]
    threshold: float
    training_rows: int
    dataset_sha256: str
    data_notice: str
