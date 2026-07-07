from __future__ import annotations

from pathlib import Path
from autodata.agents.challenger import ChallengerAgent
from autodata.agents.quality_verifier import QualityVerifierAgent
from autodata.agents.rubric_judge import RubricJudgeAgent
from autodata.agents.solver import SolverAgent
from autodata.core.config import read_prompt
from autodata.core.constants import DEFAULT_SYSTEM_PROMPT
from autodata.core.schemas import AppConfig
from autodata.llm.base import LLMClient
from autodata.pipeline.orchestrator import MainOrchestrator
from autodata.storage.jsonl_store import JsonlStore


def build_orchestrator(config: AppConfig, llm: LLMClient, output_dir: str | None = None) -> MainOrchestrator:
    prompt_root = Path("prompts") / "cs"
    challenger_prompt = read_prompt(prompt_root / "challenger.md", DEFAULT_SYSTEM_PROMPT)
    qv_prompt = read_prompt(prompt_root / "quality_verifier.md", DEFAULT_SYSTEM_PROMPT)
    solver_prompt = read_prompt(prompt_root / "solver.md", DEFAULT_SYSTEM_PROMPT)
    judge_prompt = read_prompt(prompt_root / "rubric_judge.md", DEFAULT_SYSTEM_PROMPT)

    storage = JsonlStore(output_dir or config.storage.output_dir)
    return MainOrchestrator(
        challenger=ChallengerAgent(llm, config.models.challenger, challenger_prompt),
        quality_verifier=QualityVerifierAgent(llm, config.models.quality_verifier, qv_prompt),
        weak_solver=SolverAgent(llm, config.models.weak_solver, "weak", solver_prompt),
        strong_solver=SolverAgent(llm, config.models.strong_solver, "strong", solver_prompt),
        judge=RubricJudgeAgent(llm, config.models.judge, judge_prompt),
        acceptance_cfg=config.acceptance,
        storage=storage,
        max_rounds=config.generation.max_rounds,
        weak_rollouts=config.generation.weak_rollouts,
        strong_rollouts=config.generation.strong_rollouts,
        run_strong_only_after_weak_gate=config.cost_saving.run_strong_only_after_weak_gate,
        challenger_temperature=config.generation.temperature.challenger,
        weak_temperature=config.generation.temperature.weak_solver,
        strong_temperature=config.generation.temperature.strong_solver,
        judge_temperature=config.generation.temperature.judge,
    )
