from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]  # backend/app/core -> root


class Settings(BaseSettings):
    GEMINI_API_KEY: str
    GEMINI_MODEL: str = "gemini-2.5-flash-lite"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    # Forecasting
    FORECAST_CHANGEPOINT_PRIOR_SCALE: float = 0.05
    FORECAST_INTERVAL_WIDTH: float = 0.95
    FORECAST_FOURIER_ORDER: int = 5

    # Anomaly detection
    ISOLATION_FOREST_CONTAMINATION: float = 0.05
    ZSCORE_THRESHOLD: float = 2.5

    # Tree of Thought
    TOT_BRANCHES: int = 3
    TOT_MAX_DEPTH: int = 3

    # ReAct
    REACT_MAX_ITERATIONS: int = 10

    class Config:
        env_file = str(ROOT_DIR / ".env")
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
