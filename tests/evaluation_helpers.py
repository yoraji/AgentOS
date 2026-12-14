from app.agent.creative.contracts import (
    CREATIVE_DIMENSIONS,
    CriticalFailure,
    CriticalFailureCategory,
    EvaluationContext,
    EvaluationDecisionState,
    EvaluationDimension as D,
    EvaluationFinding,
    EvaluationInterpretation,
    EvaluationReport,
    EvaluatedWeakness,
    EvaluatorConfig,
    EvidenceObservation,
    MeasurementMethod as M,
    ObservationKind as K,
    ObservationSource,
    OwnerComponent,
    ProvenanceKind,
    TrackScores,
    VerificationAuthority,
    WeaknessSeverity,
)
from app.agent.creative.rubric import DEFAULT_RUBRIC, RUBRIC_VERSION
from app.schemas import ContentPillar, StatementVerification

SHA = "a" * 64
NOW = "2026-12-14T12:00:00+00:00"


def make_obs(
    oid: str = "obs_motion_01",
    *,
    source: ObservationSource = ObservationSource.DETERMINISTIC,
    method: M = M.PILLOW_ROI_DIFF,
    kind: K = K.MOTION,
    start: float = 0.0,
    end: float | None = 3.0,
    metric: str = "center_diff",
    value: float | int | str | bool = 0.05,
    confidence: float = 1.0,
) -> EvidenceObservation:
    return EvidenceObservation(
        observation_id=oid,
        source=source,
        method=method,
        kind=kind,
        video_id="vid_test",
        artifact_sha256=SHA,
        start_seconds=start,
        end_seconds=end,
        scene_index=0,
        metric=metric,
        value=value,
        producer="test/3.1.0",
        confidence=confidence,
    )


def make_interp(
    iid: str = "int_01",
    dim: D = D.VISUAL_VARIETY,
    obs_ids: list[str] | None = None,
) -> EvaluationInterpretation:
    return EvaluationInterpretation(
        interpretation_id=iid,
        dimension=dim,
        observation_ids=obs_ids or ["obs_motion_01"],
        statement="Near-zero center ROI difference indicates frozen visual motion.",
        evaluator_id="primary-local",
        confidence=0.9,
    )


def make_weakness(
    wid: str = "w_01",
    dim: D = D.VISUAL_VARIETY,
    obs_ids: list[str] | None = None,
    *,
    severity: WeaknessSeverity = WeaknessSeverity.MAJOR,
    source: ObservationSource = ObservationSource.MODEL,
    start: float | None = 0.0,
    end: float | None = 3.0,
) -> EvaluatedWeakness:
    return EvaluatedWeakness(
        weakness_id=wid,
        dimension=dim,
        description="Scene remains static for the full beat.",
        severity=severity,
        observation_ids=obs_ids or ["obs_motion_01"],
        start_seconds=start,
        end_seconds=end,
        scene_index=0,
        owner_component=OwnerComponent.RENDERER,
        source=source,
        recommended_correction="Scale camera drift across the full beat duration.",
    )


def make_finding(
    fid: str = "find_variety",
    dim: D = D.VISUAL_VARIETY,
    score: float | None = 8.0,
    obs_ids: list[str] | None = None,
    *,
    weaknesses: list[EvaluatedWeakness] | None = None,
    confidence: float = 0.85,
    source: ObservationSource = ObservationSource.MODEL,
) -> EvaluationFinding:
    if score is None:
        return EvaluationFinding(
            finding_id=fid,
            dimension=dim,
            abstained=True,
            abstention_reason="Required observation unavailable.",
            confidence=0.0,
            source=source,
        )
    return EvaluationFinding(
        finding_id=fid,
        dimension=dim,
        score=score,
        explanation=f"{dim.value} evaluated from observed evidence.",
        observation_ids=obs_ids or ["obs_motion_01"],
        interpretations=[make_interp(f"int_{fid}", dim, obs_ids)],
        confidence=confidence,
        source=source,
        weaknesses=weaknesses or [],
    )


def make_context() -> EvaluationContext:
    return EvaluationContext(
        context_id="ctx_test_01",
        video_id="vid_test",
        version=1,
        topic="Why we procrastinate",
        objective="Explain task avoidance in plain English and give one small starting step.",
        target_audience="English-speaking TikTok viewers interested in psychology",
        content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE,
        profile_id="psychology_discipline",
        target_duration_seconds=20.0,
        intended_emotional_effect="Self-recognition followed by relief and motivation",
        creative_direction="Cinematic anime Sensei metaphor scenes, 9:16 vertical",
        script_text="Why does your brain avoid hard tasks? Start with two minutes.",
        video_ref="output/test/final.mp4",
        audio_ref="output/test/voiceover.wav",
        artifact_sha256=SHA,
        rubric_version=RUBRIC_VERSION,
    )


def make_report(
    *,
    findings: list[EvaluationFinding] | None = None,
    observations: list[EvidenceObservation] | None = None,
    critical_failures: list[CriticalFailure] | None = None,
    creative_score: float | None = 8.0,
    decision_state: EvaluationDecisionState = EvaluationDecisionState.PENDING_EVALUATION,
    disagreements=None,
    missing_evidence=None,
    available: bool = True,
) -> EvaluationReport:
    if findings is None:
        scores = {d: 8.0 for d in CREATIVE_DIMENSIONS}
        scores[D.FACTUAL_RELIABILITY] = 10.0
        findings = [
            make_finding(f"find_{c.dimension.value}", c.dimension, scores[c.dimension]) for c in DEFAULT_RUBRIC.criteria
        ]
    obs = observations if observations is not None else [make_obs()]
    scores_map = {f.dimension: f.score for f in findings if not f.abstained}
    return EvaluationReport(
        report_id="eval_test_01",
        context_id="ctx_test_01",
        video_id="vid_test",
        version=1,
        duration_seconds=20.0,
        rubric_version=RUBRIC_VERSION,
        profile_id="psychology_discipline",
        evaluator=EvaluatorConfig(evaluator_id="primary-local", role="primary", available=available),
        observations=obs,
        findings=findings,
        critical_failures=critical_failures or [],
        track_scores=TrackScores(
            factual_integrity=DEFAULT_RUBRIC.factual_score(scores_map),
            technical_correctness=9.0,
            creative_quality=creative_score if creative_score is not None else DEFAULT_RUBRIC.creative_score("psychology_discipline", scores_map),
            predicted_audience_potential=7.5,
        ),
        disagreements=disagreements or [],
        missing_evidence=missing_evidence or [],
        decision_state=decision_state,
        publish_status="blocked_by_quality_gate" if decision_state == EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE else "pending_human_approval",
        created_at=NOW,
    )


def make_factual_failure(
    *,
    verified_by: VerificationAuthority = VerificationAuthority.EVIDENCE_GRAPH,
    blocks: bool = True,
    supported: bool = False,
) -> CriticalFailure:
    verdict = StatementVerification(
        sentence="Studies prove 97.3% of people fail.",
        supported=supported,
        best_score=0.0,
        reason="Numbers ['97.3%'] not present in any matching source node.",
    )
    return CriticalFailure(
        failure_id="cf_unsupported_01",
        category=CriticalFailureCategory.FACTUAL,
        code="unsupported_claim",
        description="Unsupported numeric claim in explanation beat.",
        observation_ids=["obs_motion_01"],
        verified_by=verified_by,
        statement_verification=verdict,
        blocks_automatically=blocks,
    )


def make_technical_failure() -> CriticalFailure:
    return CriticalFailure(
        failure_id="cf_black_01",
        category=CriticalFailureCategory.TECHNICAL,
        code="black_opening",
        description="Video opens on a 1.5s black screen.",
        observation_ids=["obs_motion_01"],
        verified_by=VerificationAuthority.DETERMINISTIC_MEASUREMENT,
        blocks_automatically=True,
    )
