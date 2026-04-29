from pydantic import BaseModel, Field
from typing import List, Optional


class UserSession(BaseModel):
    user_id: str
    session_count: int
    avg_session_duration: float
    last_activity_days_ago: int
    support_tickets: int
    feature_usage_score: float
    conversation_texts: Optional[List[str]] = None


class ChurnPredictionRequest(BaseModel):
    users: List[UserSession]


class ChurnPrediction(BaseModel):
    user_id: str
    churn_probability: float
    risk_tier: str  # LOW / MEDIUM / HIGH / CRITICAL
    top_risk_factors: List[str]
    recommended_intervention: str


class ChurnPredictionResponse(BaseModel):
    total_analyzed: int
    high_risk_count: int
    predictions: List[ChurnPrediction]
    executive_summary: str


class UserBehaviorProfile(BaseModel):
    frustration_trend: float
    competitor_mentions: int
    technical_sophistication: int  # 1-10
    feature_gaps_identified: List[str]
    sentiment_avg: float
