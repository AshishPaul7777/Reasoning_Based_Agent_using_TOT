from fastapi import APIRouter
from app.api.v1.endpoints import forecasting, anomaly, churn, advisor

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(forecasting.router)
api_router.include_router(anomaly.router)
api_router.include_router(churn.router)
api_router.include_router(advisor.router)
