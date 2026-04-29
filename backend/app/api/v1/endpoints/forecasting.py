from fastapi import APIRouter, Depends
from app.models.schemas.forecasting import ForecastRequest, ForecastResponse
from app.controllers.forecasting_controller import ForecastingController
from app.dependencies import get_forecasting_controller

router = APIRouter(prefix="/forecast", tags=["Forecasting"])


@router.post("/", response_model=ForecastResponse, summary="Run traffic forecast")
async def run_forecast(
    request: ForecastRequest,
    controller: ForecastingController = Depends(get_forecasting_controller),
) -> ForecastResponse:
    return await controller.get_forecast(request)
