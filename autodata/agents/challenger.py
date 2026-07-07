from __future__ import annotations

from autodata.agents.feedback_builder import build_failure_context
from autodata.agents.json_utils import parse_model_json
from autodata.core.schemas import GeneratedExample, SourceDocument, AttemptRecord
from autodata.llm.base import LLMClient


class ChallengerAgent:
    def __init__(self, llm: LLMClient, model: str, prompt_template: str):
        self.llm = llm
        self.model = model
        self.prompt_template = prompt_template

    async def generate(
        self,
        document: SourceDocument,
        failed_attempts: list[AttemptRecord],
        round_index: int,
        temperature: float = 0.8,
    ) -> GeneratedExample:
        prompt = self._build_prompt(document, failed_attempts, round_index)
        response = await self.llm.complete(
            messages=[
                {"role": "system", "content": self.prompt_template},
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=temperature,
            response_format="json",
        )
        parsed = parse_model_json(GeneratedExample, response.content)
        return parsed  # type: ignore[return-value]

    def _build_prompt(
        self,
        document: SourceDocument,
        failed_attempts: list[AttemptRecord],
        round_index: int,
    ) -> str:
        base = f"""
SOURCE_DOCUMENT_ID: {document.id}
TITLE: {document.title or ""}
DOMAIN: {document.domain.value}

SOURCE DOCUMENT:
{document.text}
"""
        if not failed_attempts:
            return base + "\nGenerate the first candidate example."

        feedback = build_failure_context(failed_attempts)
        return base + f"""

FAILED ATTEMPTS AND FEEDBACK:
{feedback}

Generate an entirely new example from a different reasoning angle.
Do not merely rephrase a previous failed question.
"""
