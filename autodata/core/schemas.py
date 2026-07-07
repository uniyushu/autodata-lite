from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class Domain(str, Enum):
    CS = "cs"
    LEGAL = "legal"
    BUSINESS = "business"
    GENERAL = "general"


class SourceDocument(BaseModel):
    id: str
    domain: Domain = Domain.GENERAL
    title: Optional[str] = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("SourceDocument.text cannot be empty")
        return value


class RubricItem(BaseModel):
    criterion: str
    weight: int = Field(default=1, ge=1)
    category: Literal["positive", "negative"] = "positive"
    capability: Optional[str] = None


class GeneratedExample(BaseModel):
    question_type: str
    reasoning_tags: list[str] = Field(default_factory=list)
    context: str
    question: str
    reference_answer: str
    rubric: list[RubricItem]


class QualityVerificationReport(BaseModel):
    passed: bool
    leakage_verdict: Literal["NO_LEAKAGE", "LEAKS_ANSWER", "UNKNOWN"] = "UNKNOWN"
    question_verdict: Literal["GOOD", "TOO_EASY", "RECALL", "UNKNOWN"] = "UNKNOWN"
    rubric_verdict: Literal["PASS", "FAIL", "UNKNOWN"] = "UNKNOWN"
    type_consistency: Literal["CONSISTENT", "INCONSISTENT", "UNKNOWN"] = "UNKNOWN"
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""


class SolverOutput(BaseModel):
    solver_role: Literal["weak", "strong"]
    rollout_index: int
    answer: str
    model_name: str
    latency_ms: Optional[int] = None
    token_usage: dict[str, int] = Field(default_factory=dict)


class CriterionScore(BaseModel):
    criterion: str
    weight: int = Field(ge=1)
    score: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class JudgeResult(BaseModel):
    solver_role: Literal["weak", "strong"]
    rollout_index: int
    total_score: float = Field(ge=0.0, le=1.0)
    criterion_scores: list[CriterionScore] = Field(default_factory=list)
    judge_rationale: str = ""


class EvaluationSummary(BaseModel):
    weak_avg: Optional[float] = None
    weak_max: Optional[float] = None
    weak_min: Optional[float] = None
    strong_avg: Optional[float] = None
    strong_max: Optional[float] = None
    strong_min: Optional[float] = None
    gap: Optional[float] = None
    weak_has_zero: bool = False


FailureMode = Literal[
    "accepted",
    "quality_failed",
    "too_easy",
    "too_hard",
    "strong_failed",
    "gap_too_small",
    "infra_error",
    "max_rounds_exceeded",
]


class AcceptanceDecision(BaseModel):
    accepted: bool
    reason: str
    failure_mode: FailureMode
    summary: EvaluationSummary = Field(default_factory=EvaluationSummary)


class AttemptRecord(BaseModel):
    round_index: int
    example: Optional[GeneratedExample] = None
    qv_report: Optional[QualityVerificationReport] = None
    weak_outputs: list[SolverOutput] = Field(default_factory=list)
    strong_outputs: list[SolverOutput] = Field(default_factory=list)
    weak_judgments: list[JudgeResult] = Field(default_factory=list)
    strong_judgments: list[JudgeResult] = Field(default_factory=list)
    decision: Optional[AcceptanceDecision] = None
    feedback_to_challenger: str = ""


class RunResult(BaseModel):
    run_id: str
    source_document_id: str
    accepted: bool
    final_example: Optional[GeneratedExample] = None
    final_decision: AcceptanceDecision
    attempts: list[AttemptRecord] = Field(default_factory=list)


class TemperatureConfig(BaseModel):
    challenger: float = 0.8
    weak_solver: float = 0.9
    strong_solver: float = 0.5
    judge: float = 0.0


class GenerationConfig(BaseModel):
    max_rounds: int = Field(default=8, ge=1)
    weak_rollouts: int = Field(default=3, ge=1)
    strong_rollouts: int = Field(default=3, ge=1)
    temperature: TemperatureConfig = Field(default_factory=TemperatureConfig)


class ModelsConfig(BaseModel):
    main_agent: str = "mock-main"
    challenger: str = "mock-challenger"
    quality_verifier: str = "mock-verifier"
    weak_solver: str = "mock-weak"
    strong_solver: str = "mock-strong"
    judge: str = "mock-judge"


class AcceptanceConfig(BaseModel):
    weak_avg_max: Optional[float] = 0.50
    weak_max_max: Optional[float] = None
    require_no_weak_zero: bool = False
    strong_avg_min: float = 0.65
    strong_avg_max: Optional[float] = None
    gap_min: float = 0.20


class CostSavingConfig(BaseModel):
    run_strong_only_after_weak_gate: bool = True


class QualityVerifierConfig(BaseModel):
    min_rubric_items: int = 3
    max_rubric_items: int = 20
    reject_recall_questions: bool = True
    reject_context_leakage: bool = True


class StorageConfig(BaseModel):
    output_dir: str = "outputs/autodata"


class AppConfig(BaseModel):
    domain: Domain = Domain.GENERAL
    llm_provider: Literal["mock", "openai_compatible"] = "mock"
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    acceptance: AcceptanceConfig = Field(default_factory=AcceptanceConfig)
    cost_saving: CostSavingConfig = Field(default_factory=CostSavingConfig)
    quality_verifier: QualityVerifierConfig = Field(default_factory=QualityVerifierConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
