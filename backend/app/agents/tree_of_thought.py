import asyncio
from typing import List, Tuple
from app.services.gemini_service import GeminiService
from app.core.config import settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class TreeOfThoughtPlanner:
    def __init__(self, gemini_service: GeminiService):
        self.gemini = gemini_service
        self.n_branches = settings.TOT_BRANCHES
        self.max_depth = settings.TOT_MAX_DEPTH

    async def generate_thoughts(self, problem: str, n_branches: int) -> List[str]:
        prompt = f"""You are a strategic business analyst. Given the problem below, generate {n_branches} DISTINCT reasoning approaches.

Problem: {problem}

Output EXACTLY {n_branches} numbered approaches, one per line, starting with "1.", "2.", "3.", etc.
Each approach should take a different angle (e.g., data-driven, user-centric, operational, financial).
Be concise — one paragraph per approach."""
        raw = await self.gemini.generate_text(prompt)
        thoughts = []
        for line in raw.split("\n"):
            line = line.strip()
            if line and line[0].isdigit() and "." in line[:3]:
                thoughts.append(line.split(".", 1)[1].strip())
        while len(thoughts) < n_branches:
            thoughts.append(f"Alternative approach {len(thoughts)+1}: Analyze the problem from first principles.")
        return thoughts[:n_branches]

    async def evaluate_thoughts(self, thoughts: List[str], problem: str) -> List[float]:
        scores = []
        for thought in thoughts:
            score = await self.gemini.score_text(
                thought,
                f"relevance, actionability, and analytical depth for solving: {problem}"
            )
            scores.append(score)
            await asyncio.sleep(2)  # avoid bursting rate limit
        return scores

    async def expand_best_thought(self, thought: str, problem: str, depth: int) -> str:
        prompt = f"""You are solving: {problem}

You selected this reasoning approach:
{thought}

Now expand this into a full analytical response with:
1. Root cause analysis
2. Key metrics to monitor
3. Immediate actions (next 24-48h)
4. Strategic recommendations (next 30 days)

Be specific and data-oriented."""
        return await self.gemini.generate_text(prompt)

    async def solve(self, problem: str) -> Tuple[str, List[dict]]:
        """Full ToT loop: generate → score → select → expand. Returns (answer, branch_data)."""
        logger.info(f"ToT solving: {problem[:80]}...")

        thoughts = await self.generate_thoughts(problem, self.n_branches)
        scores = await self.evaluate_thoughts(thoughts, problem)

        branch_data = [
            {"branch_id": i + 1, "reasoning": t, "score": s, "selected": False}
            for i, (t, s) in enumerate(zip(thoughts, scores))
        ]

        best_idx = scores.index(max(scores))
        branch_data[best_idx]["selected"] = True
        best_thought = thoughts[best_idx]

        logger.info(f"Best branch: {best_idx+1} (score={scores[best_idx]:.2f})")

        answer = await self.expand_best_thought(best_thought, problem, depth=1)
        return answer, branch_data
