from __future__ import annotations

from typing import Literal
from autodata.core.schemas import GeneratedExample, SolverOutput
from autodata.llm.base import LLMClient


class SolverAgent:
    def __init__(
        self,
        llm: LLMClient,
        model: str,
        solver_role: Literal["weak", "strong"],
        prompt_template: str,
    ):
        self.llm = llm
        self.model = model
        self.solver_role = solver_role
        self.prompt_template = prompt_template

    async def solve(
        self,
        example: GeneratedExample,
        rollout_index: int,
        temperature: float,
    ) -> SolverOutput:
        prompt = f"""
CONTEXT:
{example.context}

QUESTION:
{example.question}

Answer using only the context.
"""
        response = await self.llm.complete(
            messages=[
                {"role": "system", "content": self.prompt_template},
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=temperature,
        )
        return SolverOutput(
            solver_role=self.solver_role,
            rollout_index=rollout_index,
            answer=response.content,
            model_name=self.model,
            token_usage=response.token_usage,
        )
