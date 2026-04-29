from fastapi import APIRouter, Depends
from app.models.schemas.anomaly import AnomalyDetectionRequest, AnomalyDetectionResponse
from app.controllers.anomaly_controller import AnomalyController
from app.dependencies import get_anomaly_controller

router = APIRouter(prefix="/anomaly", tags=["Anomaly Detection"])


@router.post("/detect", response_model=AnomalyDetectionResponse, summary="Detect anomalies in conversation logs")
async def detect_anomalies(
    request: AnomalyDetectionRequest,
    controller: AnomalyController = Depends(get_anomaly_controller),
) -> AnomalyDetectionResponse:
    return await controller.detect(request)
