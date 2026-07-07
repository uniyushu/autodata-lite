from autodata.core.schemas import AcceptanceConfig, JudgeResult, QualityVerificationReport
from autodata.pipeline.acceptance import final_acceptance


def jr(role, score):
    return JudgeResult(solver_role=role, rollout_index=0, total_score=score, criterion_scores=[])


def qv(passed=True):
    return QualityVerificationReport(
        passed=passed,
        leakage_verdict="NO_LEAKAGE",
        question_verdict="GOOD",
        rubric_verdict="PASS",
        type_consistency="CONSISTENT",
    )


def test_acceptance_passes_with_gap():
    decision = final_acceptance(
        qv(),
        [jr("weak", 0.3), jr("weak", 0.4)],
        [jr("strong", 0.8), jr("strong", 0.75)],
        AcceptanceConfig(weak_avg_max=0.5, strong_avg_min=0.65, gap_min=0.2),
    )
    assert decision.accepted


def test_too_easy_fails():
    decision = final_acceptance(
        qv(),
        [jr("weak", 0.7), jr("weak", 0.8)],
        [jr("strong", 0.9)],
        AcceptanceConfig(weak_avg_max=0.5, strong_avg_min=0.65, gap_min=0.2),
    )
    assert not decision.accepted
    assert decision.failure_mode == "too_easy"


def test_quality_fails_first():
    decision = final_acceptance(
        qv(False),
        [jr("weak", 0.3)],
        [jr("strong", 0.9)],
        AcceptanceConfig(),
    )
    assert decision.failure_mode == "quality_failed"
