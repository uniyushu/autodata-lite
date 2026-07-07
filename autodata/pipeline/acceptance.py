from __future__ import annotations

from statistics import mean
from autodata.core.schemas import (
    AcceptanceConfig,
    AcceptanceDecision,
    EvaluationSummary,
    JudgeResult,
    QualityVerificationReport,
)


def summarize_scores(
    weak_judgments: list[JudgeResult],
    strong_judgments: list[JudgeResult],
) -> EvaluationSummary:
    weak_scores = [j.total_score for j in weak_judgments]
    strong_scores = [j.total_score for j in strong_judgments]

    weak_avg = mean(weak_scores) if weak_scores else None
    strong_avg = mean(strong_scores) if strong_scores else None
    gap = strong_avg - weak_avg if strong_avg is not None and weak_avg is not None else None

    return EvaluationSummary(
        weak_avg=weak_avg,
        weak_max=max(weak_scores) if weak_scores else None,
        weak_min=min(weak_scores) if weak_scores else None,
        strong_avg=strong_avg,
        strong_max=max(strong_scores) if strong_scores else None,
        strong_min=min(strong_scores) if strong_scores else None,
        gap=gap,
        weak_has_zero=any(s == 0 for s in weak_scores),
    )


def weak_gate_passed(summary: EvaluationSummary, cfg: AcceptanceConfig) -> tuple[bool, str, str]:
    if summary.weak_avg is None:
        return False, "missing weak scores", "infra_error"

    if cfg.weak_avg_max is not None and summary.weak_avg > cfg.weak_avg_max:
        return False, f"too easy: weak_avg={summary.weak_avg:.3f}", "too_easy"

    if cfg.weak_max_max is not None and summary.weak_max is not None and summary.weak_max > cfg.weak_max_max:
        return False, f"too easy: weak_max={summary.weak_max:.3f}", "too_easy"

    if cfg.require_no_weak_zero and summary.weak_has_zero:
        return False, "too hard: weak rollout scored zero", "too_hard"

    return True, "weak gate passed", "accepted"


def final_acceptance(
    qv_report: QualityVerificationReport,
    weak_judgments: list[JudgeResult],
    strong_judgments: list[JudgeResult],
    cfg: AcceptanceConfig,
) -> AcceptanceDecision:
    summary = summarize_scores(weak_judgments, strong_judgments)

    if not qv_report.passed:
        return AcceptanceDecision(
            accepted=False,
            reason=qv_report.feedback or "; ".join(qv_report.issues) or "quality verifier failed",
            failure_mode="quality_failed",
            summary=summary,
        )

    weak_ok, weak_reason, weak_mode = weak_gate_passed(summary, cfg)
    if not weak_ok:
        return AcceptanceDecision(
            accepted=False,
            reason=weak_reason,
            failure_mode=weak_mode,  # type: ignore[arg-type]
            summary=summary,
        )

    if summary.strong_avg is None:
        return AcceptanceDecision(
            accepted=False,
            reason="missing strong scores",
            failure_mode="infra_error",
            summary=summary,
        )

    if summary.strong_avg < cfg.strong_avg_min:
        return AcceptanceDecision(
            accepted=False,
            reason=f"strong failed: strong_avg={summary.strong_avg:.3f}",
            failure_mode="strong_failed",
            summary=summary,
        )

    if cfg.strong_avg_max is not None and summary.strong_avg > cfg.strong_avg_max:
        return AcceptanceDecision(
            accepted=False,
            reason=f"too easy for strong: strong_avg={summary.strong_avg:.3f}",
            failure_mode="too_easy",
            summary=summary,
        )

    if summary.gap is None or summary.gap < cfg.gap_min:
        gap = "missing" if summary.gap is None else f"{summary.gap:.3f}"
        return AcceptanceDecision(
            accepted=False,
            reason=f"gap too small: gap={gap}",
            failure_mode="gap_too_small",
            summary=summary,
        )

    return AcceptanceDecision(
        accepted=True,
        reason="accepted",
        failure_mode="accepted",
        summary=summary,
    )
