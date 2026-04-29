from typing import List
from app.agents.tree_of_thought import TreeOfThoughtPlanner
from app.agents.react_agent import ReActAgent
from app.agents.tools.forecast_tool import ForecastTool
from app.agents.tools.anomaly_tool import AnomalyTool
from app.agents.tools.knowledge_tool import KnowledgeTool
from app.services.gemini_service import GeminiService
from app.services.forecasting_service import ForecastingService
from app.services.anomaly_service import AnomalyService
from app.models.schemas.advisor import AdvisorRequest, AdvisorResponse, ThoughtBranch, ReActStep
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class AdvisorService:
    def __init__(
        self,
        gemini_service: GeminiService,
        forecasting_service: ForecastingService,
        anomaly_service: AnomalyService,
    ):
        self.gemini = gemini_service
        self.tot = TreeOfThoughtPlanner(gemini_service)
        tools = [
            ForecastTool(forecasting_service),
            AnomalyTool(anomaly_service),
            KnowledgeTool(gemini_service),
        ]
        self.react = ReActAgent(tools, gemini_service)

    async def advise(self, request: AdvisorRequest) -> AdvisorResponse:
        thought_branches = None
        react_trace = None
        final_answer = ""
        confidence = 0.7

        if request.use_tree_of_thought:
            logger.info("Running Tree-of-Thought planning")
            tot_answer, branch_data = await self.tot.solve(request.query)
            thought_branches = [ThoughtBranch(**b) for b in branch_data]

            # Use best ToT answer as context for ReAct
            context = f"Initial analysis:\n{tot_answer}\n\nAdditional context: {request.context}"
            logger.info("Running ReAct agent with ToT context")
            react_result = await self.react.run(request.query, context)
            final_answer = react_result["final_answer"]
            react_trace = [ReActStep(**s) for s in react_result["trace"]]
            confidence = min(0.95, 0.65 + 0.05 * react_result["iterations"])
        else:
            react_result = await self.react.run(request.query, request.context)
            final_answer = react_result["final_answer"]
            react_trace = [ReActStep(**s) for s in react_result["trace"]]
            confidence = 0.75

        # Extract recommended actions
        action_prompt = f"""Based on this analysis:
{final_answer}

List exactly 3 specific, actionable next steps as a numbered list (1. 2. 3.)."""
        actions_raw = await self.gemini.generate_text(action_prompt)
        recommended_actions = []
        for line in actions_raw.split("\n"):
            line = line.strip()
            if line and line[0].isdigit() and "." in line[:3]:
                recommended_actions.append(line.split(".", 1)[1].strip())
        if not recommended_actions:
            recommended_actions = [actions_raw]

        return AdvisorResponse(
            query=request.query,
            final_answer=final_answer,
            confidence=round(confidence, 2),
            thought_branches=thought_branches,
            react_trace=react_trace,
            recommended_actions=recommended_actions[:3],
        )
