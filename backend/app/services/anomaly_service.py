import asyncio
import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.ensemble import IsolationForest
from app.core.config import settings
from app.core.logging_config import get_logger
from app.models.schemas.anomaly import (
    ConversationLog, AnomalyDetectionRequest, AnomalyAlert,
    AnomalyDetectionResponse, ConversationHealth,
)
from app.services.gemini_service import GeminiService

logger = get_logger(__name__)


class AnomalyService:
    def __init__(self, gemini_service: GeminiService):
        self.gemini = gemini_service

    def _numerical_detection(self, logs: List[ConversationLog]) -> List[Tuple[str, float]]:
        features = np.array([
            [log.avg_response_time, log.error_rate, log.satisfaction_score, log.message_count]
            for log in logs
        ])
        clf = IsolationForest(
            contamination=settings.ISOLATION_FOREST_CONTAMINATION,
            random_state=42,
        )
        labels = clf.fit_predict(features)
        scores = clf.score_samples(features)
        anomalies = []
        for i, (label, score) in enumerate(zip(labels, scores)):
            if label == -1:
                anomalies.append((logs[i].conversation_id, float(score)))
        return anomalies

    def _zscore_detection(self, logs: List[ConversationLog]) -> List[Tuple[str, float]]:
        values = np.array([log.satisfaction_score for log in logs])
        mean, std = values.mean(), values.std()
        if std == 0:
            return []
        anomalies = []
        for log in logs:
            z = (log.satisfaction_score - mean) / std
            if z < -settings.ZSCORE_THRESHOLD:
                anomalies.append((log.conversation_id, float(z)))
        return anomalies

    async def _semantic_detection(self, logs: List[ConversationLog]) -> List[Tuple[str, ConversationHealth]]:
        text_logs = [l for l in logs if l.conversation_text]
        if not text_logs:
            return []

        async def analyze_one(log: ConversationLog) -> Tuple[str, ConversationHealth]:
            data = await self.gemini.generate_structured(
                f"Analyze this chatbot conversation:\n\n{log.conversation_text}",
                ConversationHealth,
            )
            return log.conversation_id, ConversationHealth(**data)

        tasks = [analyze_one(l) for l in text_logs[:20]]  # cap at 20 for cost
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in results if not isinstance(r, Exception)]

    def _severity_from_score(self, score: float) -> str:
        if score < -0.7:
            return "CRITICAL"
        elif score < -0.5:
            return "HIGH"
        elif score < -0.3:
            return "MEDIUM"
        return "LOW"

    async def detect_anomalies(self, request: AnomalyDetectionRequest) -> AnomalyDetectionResponse:
        logs = request.logs
        alerts: List[AnomalyAlert] = []
        seen_ids = set()

        # Numerical anomalies
        numerical_anomalies = self._numerical_detection(logs)
        zscore_anomalies = {cid: z for cid, z in self._zscore_detection(logs)}

        for conv_id, iso_score in numerical_anomalies:
            log = next((l for l in logs if l.conversation_id == conv_id), None)
            if not log:
                continue
            severity = self._severity_from_score(iso_score)
            alerts.append(AnomalyAlert(
                conversation_id=conv_id,
                anomaly_type="NUMERICAL",
                severity=severity,
                zscore=zscore_anomalies.get(conv_id),
                isolation_score=iso_score,
                description=(
                    f"Abnormal metrics detected: response_time={log.avg_response_time:.2f}s, "
                    f"error_rate={log.error_rate:.2%}, satisfaction={log.satisfaction_score:.1f}/5"
                ),
                recommended_action="Investigate backend errors and escalate to engineering if error_rate > 0.3",
            ))
            seen_ids.add(conv_id)

        # Semantic anomalies
        if request.enable_semantic:
            semantic_results = await self._semantic_detection(logs)
            sentiment_scores = [h.sentiment_score for _, h in semantic_results]
            if sentiment_scores:
                mean_s = np.mean(sentiment_scores)
                std_s = np.std(sentiment_scores) or 1.0
                for conv_id, health in semantic_results:
                    z = (health.sentiment_score - mean_s) / std_s
                    if z < -settings.ZSCORE_THRESHOLD or health.user_frustration_level >= 8:
                        atype = "HYBRID" if conv_id in seen_ids else "SEMANTIC"
                        alerts.append(AnomalyAlert(
                            conversation_id=conv_id,
                            anomaly_type=atype,
                            severity="HIGH" if health.user_frustration_level >= 9 else "MEDIUM",
                            zscore=float(z),
                            description=(
                                f"Semantic anomaly: frustration={health.user_frustration_level}/10, "
                                f"sentiment={health.sentiment_score:.2f}, topic='{health.topic}'"
                            ),
                            recommended_action=(
                                "Escalate to human support agent immediately"
                                if health.user_frustration_level >= 9
                                else "Flag for quality review within 4 hours"
                            ),
                        ))

        summary_prompt = f"""Summarize these chatbot anomaly findings in 2-3 sentences for a business dashboard:
- Total conversations analyzed: {len(logs)}
- Anomalies found: {len(alerts)}
- Severity breakdown: {dict(
    [(s, sum(1 for a in alerts if a.severity == s)) for s in ["CRITICAL","HIGH","MEDIUM","LOW"]]
)}"""
        summary = await self.gemini.generate_text(summary_prompt)

        return AnomalyDetectionResponse(
            total_analyzed=len(logs),
            anomalies_found=len(alerts),
            alerts=alerts,
            summary=summary,
        )
