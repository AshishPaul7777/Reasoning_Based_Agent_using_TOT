import json
import asyncio
from typing import Any, Dict, Type
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel
from app.core.config import settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)

_MAX_RETRIES = 4
_RETRY_BASE_DELAY = 10  # seconds


class GeminiService:
    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)

    async def generate_text(self, prompt: str) -> str:
        for attempt in range(_MAX_RETRIES):
            try:
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self.client.models.generate_content(
                        model=settings.GEMINI_MODEL,
                        contents=prompt,
                    ),
                )
                return response.text.strip()
            except genai_errors.ClientError as e:
                if e.status_code == 429:
                    delay = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(f"Rate limited (429). Retrying in {delay}s (attempt {attempt+1}/{_MAX_RETRIES})")
                    await asyncio.sleep(delay)
                else:
                    raise
        raise RuntimeError("Gemini API rate limit exceeded after retries. Wait a minute and try again.")

    async def generate_structured(self, prompt: str, schema: Type[BaseModel]) -> Dict[str, Any]:
        json_prompt = f"""{prompt}

Respond ONLY with valid JSON matching this exact schema:
{json.dumps(schema.model_json_schema(), indent=2)}

Do not include markdown fences, explanations, or any text outside the JSON object."""
        raw = await self.generate_text(json_prompt)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())

    async def score_text(self, text: str, criteria: str) -> float:
        prompt = f"""Rate the following text on a scale from 0.0 to 1.0 based on: {criteria}

Text:
{text}

Respond with ONLY a decimal number between 0.0 and 1.0. Nothing else."""
        raw = await self.generate_text(prompt)
        try:
            return float(raw.strip())
        except ValueError:
            return 0.5
