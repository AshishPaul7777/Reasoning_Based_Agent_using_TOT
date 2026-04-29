from pydantic import BaseModel, Field
from typing import List, Optional


class ConversationLog(BaseModel):
    conversation_id: str
    timestamp: str
    message_count: int
    avg_response_time: float
    error_rate: float
    satisfaction_score: float
    conversation_text: Optional[str] = None


class AnomalyDetectionRequest(BaseModel):
    logs: List[ConversationLog]
    enable_semantic: bool = Field(default=True)


class AnomalyAlert(BaseModel):
    conversation_id: str
    anomaly_type: str  # NUMERICAL / SEMANTIC / HYBRID
    severity: str  # LOW / MEDIUM / HIGH / CRITICAL
    zscore: Optional[float] = None
    isolation_score: Optional[float] = None
    description: str
    recommended_action: str


class AnomalyDetectionResponse(BaseModel):
    total_analyzed: int
    anomalies_found: int
    alerts: List[AnomalyAlert]
    summary: str


class ConversationHealth(BaseModel):
    sentiment_score: float  # -1.0 to 1.0
    contains_technical_error: bool
    user_frustration_level: int  # 1-10
    topic: str
