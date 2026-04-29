import re
from typing import List, Dict, Any, Optional
from app.agents.tools.base_tool import BaseTool
from app.services.gemini_service import GeminiService
from app.core.config import settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)

REACT_SYSTEM_PROMPT = """You are an intelligent business advisor using the ReAct framework (Reason, Act, Observe).

Available tools:
{tool_descriptions}

Instructions:
- Think step by step about how to answer the question
- Use tools when you need data or facts
- After each observation, reason about what you learned
- When you have enough information, provide a final answer

Format your response as:
Thought: <your reasoning>
Action: <tool_name>
Action Input: <input to the tool>

OR when you have the answer:
Thought: <final reasoning>
Final Answer: <your complete answer>

Never skip the "Thought:" prefix. Always use exactly this format."""


class ReActAgent:
    def __init__(self, tools: List[BaseTool], gemini_service: GeminiService):
        self.tools: Dict[str, BaseTool] = {t.name: t for t in tools}
        self.gemini = gemini_service
        self.max_iterations = settings.REACT_MAX_ITERATIONS

    def _build_tool_descriptions(self) -> str:
        return "\n".join(
            f"- {name}: {tool.description}"
            for name, tool in self.tools.items()
        )

    def _parse_llm_output(self, text: str) -> Dict[str, Optional[str]]:
        text = text.strip()
        thought = action = action_input = final_answer = None

        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.+?)(?=Action Input:|$)", text, re.DOTALL)
        input_match = re.search(r"Action Input:\s*(.+?)(?=Thought:|$)", text, re.DOTALL)
        final_match = re.search(r"Final Answer:\s*(.+?)$", text, re.DOTALL)

        if thought_match:
            thought = thought_match.group(1).strip()
        if action_match:
            action = action_match.group(1).strip()
        if input_match:
            action_input = input_match.group(1).strip()
        if final_match:
            final_answer = final_match.group(1).strip()

        return {
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "final_answer": final_answer,
        }

    async def run(self, query: str, context: str = "") -> Dict[str, Any]:
        tool_descriptions = self._build_tool_descriptions()
        system_prompt = REACT_SYSTEM_PROMPT.format(tool_descriptions=tool_descriptions)

        history = []
        trace = []

        conversation = f"{system_prompt}\n\nQuestion: {query}"
        if context:
            conversation += f"\n\nAdditional context: {context}"

        for iteration in range(self.max_iterations):
            logger.info(f"ReAct iteration {iteration + 1}")

            if history:
                conversation += "\n\n" + "\n".join(history)

            response = await self.gemini.generate_text(conversation)
            parsed = self._parse_llm_output(response)

            step = {
                "step": iteration + 1,
                "thought": parsed["thought"] or "",
                "action": parsed["action"],
                "action_input": parsed["action_input"],
                "observation": None,
            }

            if parsed["final_answer"]:
                step["observation"] = "Final answer reached"
                trace.append(step)
                return {
                    "final_answer": parsed["final_answer"],
                    "trace": trace,
                    "iterations": iteration + 1,
                }

            if parsed["action"] and parsed["action"] in self.tools:
                tool = self.tools[parsed["action"]]
                tool_input = parsed["action_input"] or ""
                try:
                    observation = await tool.run(tool_input)
                except Exception as e:
                    observation = f"Tool error: {str(e)}"

                step["observation"] = observation
                history.append(
                    f"Thought: {parsed['thought']}\n"
                    f"Action: {parsed['action']}\n"
                    f"Action Input: {tool_input}\n"
                    f"Observation: {observation}"
                )
            else:
                # No valid action, generate a direct answer
                step["observation"] = "No tool called — generating direct answer"
                history.append(f"Thought: {parsed['thought']}\nObservation: (no tool used)")

            trace.append(step)

        # Max iterations reached
        final = await self.gemini.generate_text(
            f"Based on this analysis, provide a final answer to: {query}\n\nContext gathered:\n" +
            "\n".join(history)
        )
        return {
            "final_answer": final,
            "trace": trace,
            "iterations": self.max_iterations,
        }
