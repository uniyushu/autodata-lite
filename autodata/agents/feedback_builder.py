from __future__ import annotations

import json
from autodata.core.schemas import AttemptRecord


def build_failure_context(attempts: list[AttemptRecord]) -> str:
    grouped: dict[str, list[dict]] = {
        "QUALITY_FAILED": [],
        "TOO_EASY": [],
        "TOO_HARD": [],
        "STRONG_FAILED": [],
        "GAP_TOO_SMALL": [],
        "INFRA_ERROR": [],
    }

    for attempt in attempts:
        if attempt.decision is None:
            continue
        key = attempt.decision.failure_mode.upper()
        key = key if key in grouped else "INFRA_ERROR"
        grouped[key].append(
            {
                "round": attempt.round_index,
                "question": attempt.example.question if attempt.example else None,
                "reason": attempt.decision.reason,
                "summary": attempt.decision.summary.model_dump(),
                "qv_feedback": attempt.qv_report.feedback if attempt.qv_report else None,
            }
        )

    grouped["NEXT_INSTRUCTION"] = [
        {
            "message": (
                "Generate a new example from a different reasoning angle. Preserve answerability, "
                "avoid context leakage, and target a measurable weak/strong gap."
            )
        }
    ]
    return json.dumps(grouped, ensure_ascii=False, indent=2)


def build_feedback(attempt: AttemptRecord) -> str:
    if not attempt.decision:
        return ""
    summary = attempt.decision.summary
    mode = attempt.decision.failure_mode

    if mode == "quality_failed":
        return f"Quality failed: {attempt.decision.reason}"
    if mode == "too_easy":
        return f"Too easy for weak solver. weak_avg={summary.weak_avg}, weak_max={summary.weak_max}."
    if mode == "too_hard":
        return f"Too hard for weak solver. weak_min={summary.weak_min}, weak_has_zero={summary.weak_has_zero}."
    if mode == "strong_failed":
        return f"Strong solver failed. strong_avg={summary.strong_avg}. Check ambiguity or rubric harshness."
    if mode == "gap_too_small":
        return f"Strong-weak gap too small. gap={summary.gap}. Make task more discriminative."
    return attempt.decision.reason
