from fastapi import APIRouter, Depends
from app.models.schemas.advisor import AdvisorRequest, AdvisorResponse
from app.controllers.advisor_controller import AdvisorController
from app.dependencies import get_advisor_controller

router = APIRouter(prefix="/advisor", tags=["Business Advisor"])


@router.post("/ask", response_model=AdvisorResponse, summary="Ask the intelligent business advisor")
async def ask_advisor(
    request: AdvisorRequest,
    controller: AdvisorController = Depends(get_advisor_controller),
) -> AdvisorResponse:
    return await controller.advise(request)
