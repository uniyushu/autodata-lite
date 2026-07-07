from __future__ import annotations

import asyncio
from uuid import uuid4

from autodata.agents.challenger import ChallengerAgent
from autodata.agents.feedback_builder import build_feedback
from autodata.agents.quality_verifier import QualityVerifierAgent
from autodata.agents.rubric_judge import RubricJudgeAgent
from autodata.agents.solver import SolverAgent
from autodata.core.schemas import (
    AcceptanceConfig,
    AcceptanceDecision,
    AttemptRecord,
    EvaluationSummary,
    GeneratedExample,
    JudgeResult,
    RunResult,
    SolverOutput,
    SourceDocument,
)
from autodata.pipeline.acceptance import final_acceptance, summarize_scores, weak_gate_passed
from autodata.storage.jsonl_store import JsonlStore


class MainOrchestrator:
    def __init__(
        self,
        challenger: ChallengerAgent,
        quality_verifier: QualityVerifierAgent,
        weak_solver: SolverAgent,
        strong_solver: SolverAgent,
        judge: RubricJudgeAgent,
        acceptance_cfg: AcceptanceConfig,
        storage: JsonlStore,
        max_rounds: int = 8,
        weak_rollouts: int = 3,
        strong_rollouts: int = 3,
        run_strong_only_after_weak_gate: bool = True,
        challenger_temperature: float = 0.8,
        weak_temperature: float = 0.9,
        strong_temperature: float = 0.5,
        judge_temperature: float = 0.0,
    ) -> None:
        self.challenger = challenger
        self.quality_verifier = quality_verifier
        self.weak_solver = weak_solver
        self.strong_solver = strong_solver
        self.judge = judge
        self.acceptance_cfg = acceptance_cfg
        self.storage = storage
        self.max_rounds = max_rounds
        self.weak_rollouts = weak_rollouts
        self.strong_rollouts = strong_rollouts
        self.run_strong_only_after_weak_gate = run_strong_only_after_weak_gate
        self.challenger_temperature = challenger_temperature
        self.weak_temperature = weak_temperature
        self.strong_temperature = strong_temperature
        self.judge_temperature = judge_temperature

    async def run_document(self, document: SourceDocument) -> RunResult:
        run_id = str(uuid4())
        attempts: list[AttemptRecord] = []

        for round_index in range(1, self.max_rounds + 1):
            attempt = AttemptRecord(round_index=round_index)
            try:
                example = await self.challenger.generate(
                    document=document,
                    failed_attempts=attempts,
                    round_index=round_index,
                    temperature=self.challenger_temperature,
                )
                attempt.example = example

                qv_report = await self.quality_verifier.verify(document, example)
                attempt.qv_report = qv_report
                if not qv_report.passed:
                    attempt.decision = AcceptanceDecision(
                        accepted=False,
                        reason=qv_report.feedback or "quality verifier failed",
                        failure_mode="quality_failed",
                        summary=EvaluationSummary(),
                    )
                    attempt.feedback_to_challenger = build_feedback(attempt)
                    attempts.append(attempt)
                    await self.storage.save_attempt(run_id, document.id, attempt)
                    continue

                attempt.weak_outputs = await self._run_solver_rollouts(
                    self.weak_solver,
                    example,
                    self.weak_rollouts,
                    self.weak_temperature,
                )
                attempt.weak_judgments = await self._judge_outputs(example, attempt.weak_outputs)

                if self.run_strong_only_after_weak_gate:
                    partial = summarize_scores(attempt.weak_judgments, [])
                    weak_ok, weak_reason, weak_mode = weak_gate_passed(partial, self.acceptance_cfg)
                    if not weak_ok:
                        attempt.decision = AcceptanceDecision(
                            accepted=False,
                            reason=weak_reason,
                            failure_mode=weak_mode,  # type: ignore[arg-type]
                            summary=partial,
                        )
                        attempt.feedback_to_challenger = build_feedback(attempt)
                        attempts.append(attempt)
                        await self.storage.save_attempt(run_id, document.id, attempt)
                        continue

                attempt.strong_outputs = await self._run_solver_rollouts(
                    self.strong_solver,
                    example,
                    self.strong_rollouts,
                    self.strong_temperature,
                )
                attempt.strong_judgments = await self._judge_outputs(example, attempt.strong_outputs)

                attempt.decision = final_acceptance(
                    qv_report=qv_report,
                    weak_judgments=attempt.weak_judgments,
                    strong_judgments=attempt.strong_judgments,
                    cfg=self.acceptance_cfg,
                )
                attempt.feedback_to_challenger = build_feedback(attempt)
                attempts.append(attempt)
                await self.storage.save_attempt(run_id, document.id, attempt)

                if attempt.decision.accepted:
                    result = RunResult(
                        run_id=run_id,
                        source_document_id=document.id,
                        accepted=True,
                        final_example=example,
                        final_decision=attempt.decision,
                        attempts=attempts,
                    )
                    await self.storage.save_result(result)
                    return result

            except Exception as e:
                attempt.decision = AcceptanceDecision(
                    accepted=False,
                    reason=f"infrastructure error: {type(e).__name__}: {e}",
                    failure_mode="infra_error",
                    summary=EvaluationSummary(),
                )
                attempt.feedback_to_challenger = build_feedback(attempt)
                attempts.append(attempt)
                await self.storage.save_attempt(run_id, document.id, attempt)

        final_decision = AcceptanceDecision(
            accepted=False,
            reason="max rounds exceeded",
            failure_mode="max_rounds_exceeded",
            summary=attempts[-1].decision.summary if attempts and attempts[-1].decision else EvaluationSummary(),
        )
        result = RunResult(
            run_id=run_id,
            source_document_id=document.id,
            accepted=False,
            final_example=None,
            final_decision=final_decision,
            attempts=attempts,
        )
        await self.storage.save_result(result)
        return result

    async def _run_solver_rollouts(
        self,
        solver: SolverAgent,
        example: GeneratedExample,
        n: int,
        temperature: float,
    ) -> list[SolverOutput]:
        return await asyncio.gather(
            *[solver.solve(example, i, temperature) for i in range(n)]
        )

    async def _judge_outputs(
        self,
        example: GeneratedExample,
        outputs: list[SolverOutput],
    ) -> list[JudgeResult]:
        return await asyncio.gather(
            *[self.judge.score(example, output, temperature=self.judge_temperature) for output in outputs]
        )
