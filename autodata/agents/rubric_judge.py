from __future__ import annotations

from autodata.agents.json_utils import parse_model_json
from autodata.core.schemas import GeneratedExample, JudgeResult, SolverOutput
from autodata.llm.base import LLMClient


class RubricJudgeAgent:
    def __init__(self, llm: LLMClient, model: str, prompt_template: str):
        self.llm = llm
        self.model = model
        self.prompt_template = prompt_template

    async def score(
        self,
        example: GeneratedExample,
        solver_output: SolverOutput,
        temperature: float = 0.0,
    ) -> JudgeResult:
        prompt = f"""
QUESTION:
{example.question}

CONTEXT:
{example.context}

REFERENCE ANSWER:
{example.reference_answer}

RUBRIC:
{[item.model_dump() for item in example.rubric]}

SOLVER OUTPUT METADATA:
solver_role={solver_output.solver_role}
rollout_index={solver_output.rollout_index}
model_name={solver_output.model_name}

ANSWER TO GRADE:
{solver_output.answer}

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
        result = parse_model_json(JudgeResult, response.content)
        result.solver_role = solver_output.solver_role  # type: ignore[attr-defined]
        result.rollout_index = solver_output.rollout_index  # type: ignore[attr-defined]
        return result  # type: ignore[return-value]
