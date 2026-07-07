from __future__ import annotations

from autodata.agents.json_utils import parse_model_json
from autodata.core.schemas import GeneratedExample, QualityVerificationReport, SourceDocument
from autodata.llm.base import LLMClient


class QualityVerifierAgent:
    def __init__(self, llm: LLMClient, model: str, prompt_template: str):
        self.llm = llm
        self.model = model
        self.prompt_template = prompt_template

    async def verify(
        self,
        document: SourceDocument,
        example: GeneratedExample,
        temperature: float = 0.0,
    ) -> QualityVerificationReport:
        prompt = f"""
SOURCE DOCUMENT:
{document.text}

CANDIDATE EXAMPLE JSON:
{example.model_dump_json(indent=2)}

Check leakage, question quality, rubric quality, and type consistency.
Return strict JSON only.
"""
        response = await self.llm.complete(
            messages=[
                {"role": "system", "content": self.prompt_template},
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=temperature,
            response_format="json",
        )
        parsed = parse_model_json(QualityVerificationReport, response.content)
        return parsed  # type: ignore[return-value]
