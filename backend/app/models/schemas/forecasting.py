from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class ForecastRequest(BaseModel):
    periods: int = Field(default=7, ge=1, le=90, description="Number of future periods to forecast")
    frequency: str = Field(default="D", description="Frequency: D=daily, H=hourly, W=weekly")


class ForecastPoint(BaseModel):
    ds: str
    yhat: float
    yhat_lower: float
    yhat_upper: float


class ForecastMetrics(BaseModel):
    mape: float
    rmse: float


class ForecastResponse(BaseModel):
    forecast: List[ForecastPoint]
    metrics: ForecastMetrics
    llm_interpretation: str
    risk_factor: str  # LOW / MEDIUM / HIGH


class TrafficForecast(BaseModel):
    predicted_volume: int
    confidence_score: float
    risk_factor: str
    primary_reasoning: str
