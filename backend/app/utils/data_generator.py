import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List
from app.models.schemas.anomaly import ConversationLog
from app.models.schemas.churn import UserSession


def generate_traffic_dataframe(n_days: int = 180) -> pd.DataFrame:
    """Generate synthetic daily chatbot traffic with trend and seasonality."""
    base_date = datetime.now() - timedelta(days=n_days)
    dates = [base_date + timedelta(days=i) for i in range(n_days)]

    base_traffic = 1000
    records = []
    for i, date in enumerate(dates):
        trend = i * 2
        weekly = 200 * np.sin(2 * np.pi * i / 7)
        noise = random.gauss(0, 80)
        # Inject anomalous spikes
        spike = 500 if random.random() < 0.03 else 0
        volume = max(0, int(base_traffic + trend + weekly + noise + spike))
        records.append({"ds": date, "y": volume})

    return pd.DataFrame(records)


def generate_conversation_logs(n: int = 100) -> List[ConversationLog]:
    logs = []
    for i in range(n):
        is_anomaly = random.random() < 0.08
        logs.append(ConversationLog(
            conversation_id=f"conv_{i:04d}",
            timestamp=(datetime.now() - timedelta(hours=random.randint(0, 72))).isoformat(),
            message_count=random.randint(2, 20),
            avg_response_time=random.uniform(8.0, 15.0) if is_anomaly else random.uniform(0.5, 3.0),
            error_rate=random.uniform(0.3, 0.9) if is_anomaly else random.uniform(0.0, 0.05),
            satisfaction_score=random.uniform(1.0, 2.0) if is_anomaly else random.uniform(3.5, 5.0),
            conversation_text=(
                "System crashed repeatedly, completely useless, I'm switching to a competitor."
                if is_anomaly else
                "Thanks, that was helpful. Got my answer quickly."
            ),
        ))
    return logs


def generate_user_sessions(n: int = 50) -> List[UserSession]:
    users = []
    for i in range(n):
        is_at_risk = random.random() < 0.25
        users.append(UserSession(
            user_id=f"user_{i:04d}",
            session_count=random.randint(1, 5) if is_at_risk else random.randint(10, 50),
            avg_session_duration=random.uniform(1.0, 3.0) if is_at_risk else random.uniform(8.0, 30.0),
            last_activity_days_ago=random.randint(20, 60) if is_at_risk else random.randint(0, 7),
            support_tickets=random.randint(5, 15) if is_at_risk else random.randint(0, 2),
            feature_usage_score=random.uniform(0.0, 0.2) if is_at_risk else random.uniform(0.5, 1.0),
            conversation_texts=(
                ["Your product is worse than Competitor X", "I keep hitting errors"]
                if is_at_risk else
                ["Love this feature", "Quick and easy to use"]
            ),
        ))
    return users
