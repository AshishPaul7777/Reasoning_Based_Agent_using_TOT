from app.services.forecasting_service import ForecastingService
from app.models.schemas.forecasting import ForecastRequest, ForecastResponse
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class ForecastingController:
    def __init__(self, service: ForecastingService):
        self.service = service

    async def get_forecast(self, request: ForecastRequest) -> ForecastResponse:
        logger.info(f"Forecast request: periods={request.periods}, freq={request.frequency}")
        return await self.service.run_forecast(
            periods=request.periods,
            frequency=request.frequency,
        )
