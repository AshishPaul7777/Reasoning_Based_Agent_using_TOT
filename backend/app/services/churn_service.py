import asyncio
import numpy as np
from typing import List, Dict, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from app.core.logging_config import get_logger
from app.models.schemas.churn import (
    UserSession, ChurnPredictionRequest, ChurnPrediction,
    ChurnPredictionResponse, UserBehaviorProfile,
)
from app.services.gemini_service import GeminiService

logger = get_logger(__name__)


def _risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "CRITICAL"
    elif prob >= 0.50:
        return "HIGH"
    elif prob >= 0.25:
        return "MEDIUM"
    return "LOW"


class ChurnService:
    def __init__(self, gemini_service: GeminiService):
        self.gemini = gemini_service

    async def _extract_behavior_profile(self, user: UserSession) -> UserBehaviorProfile:
        if not user.conversation_texts:
            return UserBehaviorProfile(
                frustration_trend=0.0,
                competitor_mentions=0,
                technical_sophistication=5,
                feature_gaps_identified=[],
                sentiment_avg=0.0,
            )
        texts = "\n".join(user.conversation_texts[:5])
        data = await self.gemini.generate_structured(
            f"Analyze this user's conversation history and extract behavioral signals:\n\n{texts}",
            UserBehaviorProfile,
        )
        return UserBehaviorProfile(**data)

    def _build_feature_vector(self, user: UserSession, profile: UserBehaviorProfile) -> List[float]:
        return [
            user.session_count,
            user.avg_session_duration,
            user.last_activity_days_ago,
            user.support_tickets,
            user.feature_usage_score,
            profile.frustration_trend,
            float(profile.competitor_mentions),
            float(profile.technical_sophistication),
            float(len(profile.feature_gaps_identified)),
            profile.sentiment_avg,
        ]

    def _train_rf(self, X: np.ndarray) -> tuple:
        """Train a Random Forest on heuristic labels derived from hard features."""
        hard_labels = []
        for row in X:
            session_count, avg_duration, days_inactive, tickets, feature_score = row[:5]
            score = 0
            if session_count < 5:
                score += 2
            if days_inactive > 14:
                score += 2
            if tickets > 3:
                score += 1
            if feature_score < 0.3:
                score += 2
            if avg_duration < 5:
                score += 1
            hard_labels.append(1 if score >= 4 else 0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        clf.fit(X_scaled, hard_labels)
        return clf, scaler

    def _top_risk_factors(self, user: UserSession, profile: UserBehaviorProfile) -> List[str]:
        factors = []
        if user.last_activity_days_ago > 14:
            factors.append(f"Inactive for {user.last_activity_days_ago} days")
        if user.session_count < 5:
            factors.append(f"Very low engagement ({user.session_count} sessions)")
        if user.support_tickets > 3:
            factors.append(f"High support ticket volume ({user.support_tickets})")
        if user.feature_usage_score < 0.3:
            factors.append("Poor feature adoption")
        if profile.competitor_mentions > 0:
            factors.append(f"Mentioned competitors {profile.competitor_mentions} time(s)")
        if profile.frustration_trend > 0.5:
            factors.append("Rising frustration trend detected in conversations")
        return factors[:4] or ["No dominant risk factors identified"]

    async def predict_churn(self, request: ChurnPredictionRequest) -> ChurnPredictionResponse:
        users = request.users

        # Extract LLM soft features in parallel
        profile_tasks = [self._extract_behavior_profile(u) for u in users]
        profiles = await asyncio.gather(*profile_tasks, return_exceptions=True)

        feature_matrix = []
        valid_users = []
        valid_profiles = []
        for u, p in zip(users, profiles):
            if isinstance(p, Exception):
                logger.warning(f"Profile extraction failed for {u.user_id}: {p}")
                p = UserBehaviorProfile(
                    frustration_trend=0.0, competitor_mentions=0,
                    technical_sophistication=5, feature_gaps_identified=[], sentiment_avg=0.0,
                )
            fv = self._build_feature_vector(u, p)
            feature_matrix.append(fv)
            valid_users.append(u)
            valid_profiles.append(p)

        X = np.array(feature_matrix)
        clf, scaler = self._train_rf(X)
        X_scaled = scaler.transform(X)
        probabilities = clf.predict_proba(X_scaled)[:, 1]

        predictions = []
        for user, profile, prob in zip(valid_users, valid_profiles, probabilities):
            tier = _risk_tier(float(prob))
            risk_factors = self._top_risk_factors(user, profile)
            intervention = await self._get_intervention(user, profile, tier)
            predictions.append(ChurnPrediction(
                user_id=user.user_id,
                churn_probability=round(float(prob), 3),
                risk_tier=tier,
                top_risk_factors=risk_factors,
                recommended_intervention=intervention,
            ))

        predictions.sort(key=lambda p: p.churn_probability, reverse=True)
        high_risk = sum(1 for p in predictions if p.risk_tier in ("HIGH", "CRITICAL"))

        exec_prompt = f"""Write a 2-sentence executive summary for a churn risk report:
- Users analyzed: {len(predictions)}
- High/Critical risk: {high_risk}
- Top risk signal: {predictions[0].top_risk_factors[0] if predictions else 'none'}"""
        exec_summary = await self.gemini.generate_text(exec_prompt)

        return ChurnPredictionResponse(
            total_analyzed=len(predictions),
            high_risk_count=high_risk,
            predictions=predictions,
            executive_summary=exec_summary,
        )

    async def _get_intervention(
        self, user: UserSession, profile: UserBehaviorProfile, tier: str
    ) -> str:
        if tier == "CRITICAL":
            prompt = (
                f"User {user.user_id} is at CRITICAL churn risk. "
                f"Inactive {user.last_activity_days_ago} days, {user.support_tickets} tickets. "
                f"Suggest ONE specific retention intervention in 1 sentence."
            )
            return await self.gemini.generate_text(prompt)
        elif tier == "HIGH":
            return "Schedule personalized check-in call within 48 hours and offer feature training."
        elif tier == "MEDIUM":
            return "Send targeted re-engagement email with relevant use-case examples."
        return "Continue standard customer success touchpoints."
