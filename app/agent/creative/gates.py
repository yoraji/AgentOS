from typing import Literal

from pydantic import Field

from app.agent.creative.contracts import (
    CREATIVE_DIMENSIONS,
    CriticalFailureCategory,
    EvaluationDecisionState,
    EvaluationReport,
    ObservationKind,
    StrictContract,
    VerificationAuthority,
    WeaknessSeverity,
)


class GateConfig(StrictContract):
    min_creative_score: float = Field(default=7.0, ge=0.0, le=10.0)
    min_dimension_score: float = Field(default=5.5, ge=0.0, le=10.0)
    min_factual_score: float = Field(default=8.0, ge=0.0, le=10.0)
    min_confidence: float = Field(default=0.4, ge=0.0, le=1.0)
    score_disagreement_delta: float = Field(default=2.0, ge=0.5, le=10.0)


class GateDecision(StrictContract):
    decision_state: EvaluationDecisionState
    publish_status: Literal["pending_human_approval", "blocked_by_quality_gate"]
    requires_human_review: bool = False
    blocking_failure_ids: list[str] = Field(default_factory=list)
    requested_observations: list[ObservationKind] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


def evaluate_gate(report: EvaluationReport, config: GateConfig | None = None) -> GateDecision:
    cfg = config or GateConfig()

    if not report.evaluator.available and not report.findings:
        return GateDecision(
            decision_state=EvaluationDecisionState.EVALUATION_FAILED,
            publish_status="pending_human_approval",
            reasons=["Evaluator is unavailable and produced no findings."],
        )

    blocking = [cf for cf in report.critical_failures if cf.blocks_automatically]
    if blocking:
        return GateDecision(
            decision_state=EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE,
            publish_status="blocked_by_quality_gate",
            blocking_failure_ids=[cf.failure_id for cf in blocking],
            reasons=[f"{cf.category.value}:{cf.code} verified by {cf.verified_by.value}" for cf in blocking],
        )

    unverified_assertions = [
        cf for cf in report.critical_failures
        if not cf.blocks_automatically
        and cf.category in (CriticalFailureCategory.FACTUAL, CriticalFailureCategory.POLICY)
        and cf.verified_by == VerificationAuthority.AI_ASSERTION
    ]
    if unverified_assertions:
        obs_map = {o.observation_id: o for o in report.observations}
        requested = list(
            dict.fromkeys(
                [ObservationKind.FACTUAL_VERIFICATION]
                + [obs_map[oid].kind for cf in unverified_assertions for oid in cf.observation_ids if oid in obs_map]
            )
        )
        return GateDecision(
            decision_state=EvaluationDecisionState.NEEDS_MORE_EVIDENCE,
            publish_status="pending_human_approval",
            requested_observations=requested,
            reasons=[
                f"Unverified {cf.category.value} assertion '{cf.code}' requires EvidenceGraph or human verification before blocking."
                for cf in unverified_assertions
            ],
        )

    for dis in report.disagreements:
        if dis.resolution == "needs_more_evidence":
            return GateDecision(
                decision_state=EvaluationDecisionState.NEEDS_MORE_EVIDENCE,
                publish_status="pending_human_approval",
                requested_observations=list(dis.requested_observations),
                reasons=[f"Evaluator disagreement on {dis.dimension.value} requires additional inspection."],
            )

    unresolved_major = [
        d for d in report.disagreements
        if d.resolution in ("unresolved", "escalated_to_human")
        and d.severity in (WeaknessSeverity.MAJOR, WeaknessSeverity.CRITICAL)
    ]
    if unresolved_major:
        return GateDecision(
            decision_state=EvaluationDecisionState.PENDING_HUMAN_APPROVAL,
            publish_status="pending_human_approval",
            requires_human_review=True,
            reasons=[f"Unresolved {d.severity.value} evaluator disagreement on {d.dimension.value}." for d in unresolved_major],
        )

    factual = next((f for f in report.findings if f.dimension.value == "factual_reliability"), None)
    if factual is not None and not factual.abstained and factual.score is not None and factual.score < cfg.min_factual_score:
        return GateDecision(
            decision_state=EvaluationDecisionState.NEEDS_MORE_EVIDENCE,
            publish_status="pending_human_approval",
            requested_observations=[ObservationKind.FACTUAL_VERIFICATION],
            reasons=["Low factual reliability score lacks an auto-blocking EvidenceGraph-verified CriticalFailure."],
        )

    low_conf_major = [
        w
        for f in report.findings if f.dimension in CREATIVE_DIMENSIONS
        for w in f.weaknesses
        if f.confidence < cfg.min_confidence and w.severity in (WeaknessSeverity.MAJOR, WeaknessSeverity.CRITICAL)
    ]
    if low_conf_major:
        return GateDecision(
            decision_state=EvaluationDecisionState.PENDING_HUMAN_APPROVAL,
            publish_status="pending_human_approval",
            requires_human_review=True,
            reasons=[f"Low-confidence major criticism on {w.dimension.value} requires human judgment." for w in low_conf_major],
        )

    creative = report.track_scores.creative_quality
    weak_dims = [
        f for f in report.findings
        if f.dimension in CREATIVE_DIMENSIONS and not f.abstained and f.score is not None and f.score < cfg.min_dimension_score
    ]
    major_ws = [
        w for f in report.findings if f.dimension in CREATIVE_DIMENSIONS
        for w in f.weaknesses if w.severity == WeaknessSeverity.MAJOR
    ]
    if (creative is not None and creative < cfg.min_creative_score) or weak_dims or major_ws:
        reasons: list[str] = []
        if creative is not None and creative < cfg.min_creative_score:
            reasons.append(f"Creative score {creative:.2f} below {cfg.min_creative_score:.2f}.")
        reasons.extend(f"Dimension {f.dimension.value} scored {f.score:.2f}." for f in weak_dims)
        reasons.extend(f"Major weakness {w.weakness_id}: {w.description[:120]}" for w in major_ws[:4])
        if report.missing_evidence:
            reasons.append(f"Additional evidence still missing for full coverage: {[k.value for k in report.missing_evidence]}")
        return GateDecision(
            decision_state=EvaluationDecisionState.IMPROVEMENT_REQUIRED,
            publish_status="pending_human_approval",
            reasons=reasons,
        )

    if report.missing_evidence:
        return GateDecision(
            decision_state=EvaluationDecisionState.NEEDS_MORE_EVIDENCE,
            publish_status="pending_human_approval",
            requested_observations=list(report.missing_evidence),
            reasons=[f"Missing required observations: {[k.value for k in report.missing_evidence]}"],
        )

    abstained_required = [f for f in report.findings if f.abstained and f.dimension in CREATIVE_DIMENSIONS]
    if abstained_required:
        return GateDecision(
            decision_state=EvaluationDecisionState.NEEDS_MORE_EVIDENCE,
            publish_status="pending_human_approval",
            requested_observations=list(dict.fromkeys(k for f in abstained_required for k in _default_kinds(f.dimension))),
            reasons=[f"Abstained on {f.dimension.value}: {f.abstention_reason}" for f in abstained_required],
        )

    if creative is None:
        return GateDecision(
            decision_state=EvaluationDecisionState.NEEDS_MORE_EVIDENCE,
            publish_status="pending_human_approval",
            reasons=["No creative dimension scores available."],
        )

    return GateDecision(
        decision_state=EvaluationDecisionState.EVALUATION_PASSED,
        publish_status="pending_human_approval",
        reasons=["All internal evaluation gates passed; awaiting mandatory human approval."],
    )


def apply_gate_decision(report: EvaluationReport, decision: GateDecision) -> EvaluationReport:
    return report.model_copy(
        update={
            "decision_state": decision.decision_state,
            "publish_status": decision.publish_status,
        }
    )


def _default_kinds(dimension) -> list[ObservationKind]:
    from app.agent.creative.rubric import DEFAULT_RUBRIC

    criterion = next(c for c in DEFAULT_RUBRIC.criteria if c.dimension == dimension)
    return list(criterion.required_observation_kinds)
