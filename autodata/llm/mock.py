from __future__ import annotations

import json
import re
from autodata.llm.base import LLMClient, LLMMessage, LLMResponse, normalize_messages


class MockLLMClient(LLMClient):
    """Deterministic fake LLM for local smoke tests and demos."""

    async def complete(
        self,
        messages: list[LLMMessage | dict[str, str]],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: str | None = None,
    ) -> LLMResponse:
        text = "\n".join(m["content"] for m in normalize_messages(messages))
        lower_model = model.lower()

        if "challenger" in lower_model:
            content = self._challenger(text)
        elif "verifier" in lower_model or "quality" in lower_model:
            content = self._verifier(text)
        elif "weak" in lower_model:
            content = self._weak_answer(text)
        elif "strong" in lower_model:
            content = self._strong_answer(text)
        elif "judge" in lower_model:
            content = self._judge(text)
        else:
            content = "{}" if response_format == "json" else "mock response"

        return LLMResponse(
            content=content,
            model=model,
            raw={"mock": True},
            token_usage={"prompt_tokens": len(text.split()), "completion_tokens": len(content.split())},
        )

    def _challenger(self, prompt: str) -> str:
        # First round intentionally too easy if no failed feedback is present; later rounds become accepted.
        failed = "FAILED ATTEMPTS" in prompt or "TOO_EASY" in prompt or "failure" in prompt.lower()
        if not failed:
            question = "What is the main purpose of using weak and strong solvers in the system?"
            answer = "They are used to estimate whether generated samples are too easy, too hard, or discriminative."
            qtype = "concept recall"
        else:
            question = (
                "Given a generated sample, explain why requiring both a high strong-solver score "
                "and a sufficient strong-weak score gap makes the sample useful for training."
            )
            answer = (
                "A high strong-solver score shows the task is answerable and the rubric is not broken. "
                "A low weak-solver score plus a large gap shows the sample exposes a capability weakness, "
                "creating a useful learning signal rather than an already-solved or impossible example."
            )
            qtype = "training signal diagnosis"

        obj = {
            "question_type": qtype,
            "reasoning_tags": ["evaluation", "weak_strong_gap", "data_quality"],
            "context": (
                "The pipeline evaluates generated questions using a weak solver and a strong solver. "
                "Accepted examples should pass quality checks, be answerable by the strong solver, "
                "and reveal a measurable performance gap between weak and strong solvers."
            ),
            "question": question,
            "reference_answer": answer,
            "rubric": [
                {"criterion": "Explains the role of the strong solver as an answerability check", "weight": 1, "category": "positive", "capability": "answerability"},
                {"criterion": "Explains the role of the weak solver as a capability probe", "weight": 1, "category": "positive", "capability": "weakness_detection"},
                {"criterion": "Connects the score gap to useful training signal", "weight": 2, "category": "positive", "capability": "training_signal"},
                {"criterion": "Avoids claiming that harder is always better", "weight": 1, "category": "negative", "capability": "calibration"},
            ],
        }
        return json.dumps(obj, ensure_ascii=False)

    def _verifier(self, prompt: str) -> str:
        recall = "concept recall" in prompt.lower()
        obj = {
            "passed": not recall,
            "leakage_verdict": "NO_LEAKAGE",
            "question_verdict": "RECALL" if recall else "GOOD",
            "rubric_verdict": "PASS",
            "type_consistency": "CONSISTENT",
            "issues": ["Question is mostly recall, not reasoning."] if recall else [],
            "feedback": "Ask for an explanation of why the acceptance criteria improve training signal." if recall else "",
        }
        return json.dumps(obj, ensure_ascii=False)

    def _weak_answer(self, prompt: str) -> str:
        if "sufficient strong-weak score gap" in prompt:
            return "It helps because the question is harder and the strong solver is better."
        return "The weak and strong solvers compare difficulty."

    def _strong_answer(self, prompt: str) -> str:
        return (
            "The strong solver verifies that the task is answerable and that the rubric can reward a good solution. "
            "The weak solver estimates whether the target model already solves the task. A large strong-weak gap "
            "means the example is neither trivial nor impossible: it targets a real weakness while preserving a reliable "
            "reference signal for training."
        )

    def _judge(self, prompt: str) -> str:
        role = "weak" if "solver_role='weak'" in prompt or '"solver_role":"weak"' in prompt or "mock-weak" in prompt else "strong"
        rollout_match = re.search(r"rollout_index[^0-9]*(\d+)", prompt)
        rollout_index = int(rollout_match.group(1)) if rollout_match else 0
        is_strong_answer = "neither trivial nor impossible" in prompt or "reference signal" in prompt
        total = 0.82 if is_strong_answer else 0.38
        obj = {
            "solver_role": role,
            "rollout_index": rollout_index,
            "total_score": total,
            "criterion_scores": [
                {"criterion": "Explains answerability", "weight": 1, "score": 0.85 if is_strong_answer else 0.35, "rationale": "mock score"},
                {"criterion": "Explains weak-solver probe", "weight": 1, "score": 0.80 if is_strong_answer else 0.40, "rationale": "mock score"},
                {"criterion": "Connects gap to training signal", "weight": 2, "score": 0.82 if is_strong_answer else 0.38, "rationale": "mock score"},
            ],
            "judge_rationale": "Mock rubric judgment.",
        }
        return json.dumps(obj, ensure_ascii=False)
