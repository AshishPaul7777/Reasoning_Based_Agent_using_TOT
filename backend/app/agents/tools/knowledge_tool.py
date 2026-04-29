from app.agents.tools.base_tool import BaseTool
from app.services.gemini_service import GeminiService

KNOWLEDGE_BASE = {
    "churn": "Churn occurs when users stop engaging. Key signals: declining session count, high frustration, competitor mentions.",
    "forecasting": "Traffic forecasting uses Prophet with business-hours seasonality. MAPE < 10% is good accuracy.",
    "anomaly": "Anomalies are detected via Isolation Forest (numerical) and Z-Score on LLM-extracted semantic features.",
    "satisfaction": "Satisfaction scores below 3/5 indicate at-risk users. Correlates with frustration_level > 7.",
    "sla": "SLA breach threshold: avg_response_time > 5 seconds or error_rate > 0.1.",
}


class KnowledgeTool(BaseTool):
    name = "knowledge_tool"
    description = (
        "Looks up business knowledge and definitions. "
        "Input: a topic keyword like 'churn', 'forecasting', 'anomaly', 'satisfaction', or 'sla'."
    )

    def __init__(self, gemini_service: GeminiService):
        self.gemini_service = gemini_service

    async def run(self, input_str: str) -> str:
        key = input_str.strip().lower()
        for topic, content in KNOWLEDGE_BASE.items():
            if topic in key:
                return content
        # Fallback: ask Gemini for general business knowledge
        answer = await self.gemini_service.generate_text(
            f"Answer this business question concisely (2-3 sentences): {input_str}"
        )
        return answer
