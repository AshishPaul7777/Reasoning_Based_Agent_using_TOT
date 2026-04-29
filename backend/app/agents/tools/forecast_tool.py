from app.agents.tools.base_tool import BaseTool


class ForecastTool(BaseTool):
    name = "forecast_tool"
    description = (
        "Retrieves chatbot traffic forecast for upcoming periods. "
        "Input: number of periods (integer as string, e.g. '7')."
    )

    def __init__(self, forecasting_service):
        self.forecasting_service = forecasting_service

    async def run(self, input_str: str) -> str:
        try:
            periods = int(input_str.strip())
        except ValueError:
            periods = 7
        result = await self.forecasting_service.run_forecast(periods=periods)
        top = result.forecast[:3]
        lines = [f"{p.ds}: predicted={p.yhat:.0f} (±{(p.yhat_upper - p.yhat_lower)/2:.0f})" for p in top]
        return f"Forecast (next {periods} periods) - MAPE: {result.metrics.mape:.2f}%\n" + "\n".join(lines)
