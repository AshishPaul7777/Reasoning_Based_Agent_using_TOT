from functools import lru_cache
from app.services.gemini_service import GeminiService
from app.services.forecasting_service import ForecastingService
from app.services.anomaly_service import AnomalyService
from app.services.churn_service import ChurnService
from app.services.advisor_service import AdvisorService
from app.controllers.forecasting_controller import ForecastingController
from app.controllers.anomaly_controller import AnomalyController
from app.controllers.churn_controller import ChurnController
from app.controllers.advisor_controller import AdvisorController


@lru_cache()
def get_gemini_service() -> GeminiService:
    return GeminiService()


@lru_cache()
def get_forecasting_service() -> ForecastingService:
    return ForecastingService(get_gemini_service())


@lru_cache()
def get_anomaly_service() -> AnomalyService:
    return AnomalyService(get_gemini_service())


@lru_cache()
def get_churn_service() -> ChurnService:
    return ChurnService(get_gemini_service())


@lru_cache()
def get_advisor_service() -> AdvisorService:
    return AdvisorService(
        get_gemini_service(),
        get_forecasting_service(),
        get_anomaly_service(),
    )


def get_forecasting_controller() -> ForecastingController:
    return ForecastingController(get_forecasting_service())


def get_anomaly_controller() -> AnomalyController:
    return AnomalyController(get_anomaly_service())


def get_churn_controller() -> ChurnController:
    return ChurnController(get_churn_service())


def get_advisor_controller() -> AdvisorController:
    return AdvisorController(get_advisor_service())
