from fastapi import APIRouter, Depends
from app.models.schemas.churn import ChurnPredictionRequest, ChurnPredictionResponse
from app.controllers.churn_controller import ChurnController
from app.dependencies import get_churn_controller

router = APIRouter(prefix="/churn", tags=["Churn Prediction"])


@router.post("/predict", response_model=ChurnPredictionResponse, summary="Predict user churn risk")
async def predict_churn(
    request: ChurnPredictionRequest,
    controller: ChurnController = Depends(get_churn_controller),
) -> ChurnPredictionResponse:
    return await controller.predict(request)
