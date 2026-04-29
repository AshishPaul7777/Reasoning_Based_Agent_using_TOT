from app.services.anomaly_service import AnomalyService
from app.models.schemas.anomaly import AnomalyDetectionRequest, AnomalyDetectionResponse
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class AnomalyController:
    def __init__(self, service: AnomalyService):
        self.service = service

    async def detect(self, request: AnomalyDetectionRequest) -> AnomalyDetectionResponse:
        logger.info(f"Anomaly detection: {len(request.logs)} logs, semantic={request.enable_semantic}")
        return await self.service.detect_anomalies(request)
