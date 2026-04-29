from app.agents.tools.base_tool import BaseTool


class AnomalyTool(BaseTool):
    name = "anomaly_tool"
    description = (
        "Scans recent chatbot conversation logs for anomalies. "
        "Input: 'numerical' for metric anomalies or 'semantic' for conversation health anomalies."
    )

    def __init__(self, anomaly_service):
        self.anomaly_service = anomaly_service

    async def run(self, input_str: str) -> str:
        from app.utils.data_generator import generate_conversation_logs
        logs = generate_conversation_logs(n=50)
        enable_semantic = "semantic" in input_str.lower()
        from app.models.schemas.anomaly import AnomalyDetectionRequest
        request = AnomalyDetectionRequest(logs=logs, enable_semantic=enable_semantic)
        result = await self.anomaly_service.detect_anomalies(request)
        return (
            f"Analyzed {result.total_analyzed} conversations. "
            f"Found {result.anomalies_found} anomalies.\n{result.summary}"
        )
