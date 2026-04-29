from app.services.advisor_service import AdvisorService
from app.models.schemas.advisor import AdvisorRequest, AdvisorResponse
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class AdvisorController:
    def __init__(self, service: AdvisorService):
        self.service = service

    async def advise(self, request: AdvisorRequest) -> AdvisorResponse:
        logger.info(f"Advisor request: {request.query[:80]}")
        return await self.service.advise(request)
