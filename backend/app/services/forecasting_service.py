import asyncio
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from typing import List
from app.core.config import settings
from app.core.logging_config import get_logger
from app.models.schemas.forecasting import ForecastPoint, ForecastMetrics, ForecastResponse
from app.services.gemini_service import GeminiService
from app.utils.data_generator import generate_traffic_dataframe
from app.utils.metrics import mape as calc_mape, rmse as calc_rmse

logger = get_logger(__name__)


class ForecastingService:
    def __init__(self, gemini_service: GeminiService):
        self.gemini = gemini_service

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        q1 = df["y"].quantile(0.25)
        q3 = df["y"].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df = df[(df["y"] >= lower) & (df["y"] <= upper)].copy()
        df["y"] = df["y"].ffill()
        return df

    def _build_model(self) -> Prophet:
        model = Prophet(
            changepoint_prior_scale=settings.FORECAST_CHANGEPOINT_PRIOR_SCALE,
            interval_width=settings.FORECAST_INTERVAL_WIDTH,
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=False,
        )
        model.add_seasonality(
            name="business_hours",
            period=1,
            fourier_order=settings.FORECAST_FOURIER_ORDER,
        )
        return model

    def _run_prophet(self, df: pd.DataFrame, periods: int, freq: str) -> pd.DataFrame:
        clean_df = self._remove_outliers(df)
        model = self._build_model()
        model.fit(clean_df)
        future = model.make_future_dataframe(periods=periods, freq=freq)
        forecast = model.predict(future)
        return forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    def _compute_metrics(self, df: pd.DataFrame) -> ForecastMetrics:
        clean_df = self._remove_outliers(df)
        if len(clean_df) < 30:
            return ForecastMetrics(mape=0.0, rmse=0.0)
        try:
            model = self._build_model()
            model.fit(clean_df)
            cv = cross_validation(model, initial="60 days", period="30 days", horizon="7 days")
            pm = performance_metrics(cv)
            return ForecastMetrics(
                mape=round(pm["mape"].mean() * 100, 2),
                rmse=round(pm["rmse"].mean(), 2),
            )
        except Exception as e:
            logger.warning(f"Cross-validation failed: {e}")
            return ForecastMetrics(mape=0.0, rmse=0.0)

    async def run_forecast(self, periods: int = 7, frequency: str = "D") -> ForecastResponse:
        df = generate_traffic_dataframe(n_days=180)
        loop = asyncio.get_event_loop()

        forecast_df = await loop.run_in_executor(
            None, lambda: self._run_prophet(df, periods, frequency)
        )
        metrics = await loop.run_in_executor(
            None, lambda: self._compute_metrics(df)
        )

        forecast_points = [
            ForecastPoint(
                ds=str(row["ds"].date()),
                yhat=round(row["yhat"], 1),
                yhat_lower=round(row["yhat_lower"], 1),
                yhat_upper=round(row["yhat_upper"], 1),
            )
            for _, row in forecast_df.iterrows()
        ]

        summary = "\n".join(
            f"{p.ds}: {p.yhat:.0f} ({p.yhat_lower:.0f}–{p.yhat_upper:.0f})"
            for p in forecast_points[:5]
        )

        llm_prompt = f"""You are a business analyst. Interpret this chatbot traffic forecast:

{summary}

MAPE: {metrics.mape:.2f}%, RMSE: {metrics.rmse:.2f}

Provide:
1. Key trend insight (1 sentence)
2. Staffing/capacity recommendation
3. Risk level (LOW/MEDIUM/HIGH) with brief justification"""

        interpretation = await self.gemini.generate_text(llm_prompt)

        risk = "LOW"
        if metrics.mape > 15:
            risk = "HIGH"
        elif metrics.mape > 8:
            risk = "MEDIUM"

        return ForecastResponse(
            forecast=forecast_points,
            metrics=metrics,
            llm_interpretation=interpretation,
            risk_factor=risk,
        )
