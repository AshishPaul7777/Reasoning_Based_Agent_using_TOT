from app.services.churn_service import ChurnService
from app.models.schemas.churn import ChurnPredictionRequest, ChurnPredictionResponse
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class ChurnController:
    def __init__(self, service: ChurnService):
        self.service = service

    async def predict(self, request: ChurnPredictionRequest) -> ChurnPredictionResponse:
        logger.info(f"Churn prediction: {len(request.users)} users")
        return await self.service.predict_churn(request)
