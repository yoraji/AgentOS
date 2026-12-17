import math
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agent.creative.models import ObservationSource, OwnerComponent, WeaknessSeverity
from app.schemas import ContentPillar, StatementVerification

EVALUATION_SCHEMA_VERSION = "3.1.0"
SCORE_BANDS = ("0-2", "3-4", "5-6", "7-8", "9-10")
TIMESTAMP_TOLERANCE_SECONDS = 0.5


class StrictContract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvaluationDimension(str, Enum):
    HOOK_STRENGTH = "hook_strength"
    STORYTELLING = "storytelling"
    NARRATIVE_COHERENCE = "narrative_coherence"
    EMOTIONAL_ENGAGEMENT = "emotional_engagement"
    VISUAL_RELEVANCE = "visual_relevance"
    VISUAL_VARIETY = "visual_variety"
    PACING = "pacing"
    NARRATION_QUALITY = "narration_quality"
    AUDIO_QUALITY = "audio_quality"
    CAPTION_QUALITY = "caption_quality"
    ENDING_EFFECTIVENESS = "ending_effectiveness"
    FACTUAL_RELIABILITY = "factual_reliability"


CREATIVE_DIMENSIONS: tuple[EvaluationDimension, ...] = tuple(
    d for d in EvaluationDimension if d is not EvaluationDimension.FACTUAL_RELIABILITY
)


class EvaluationDecisionState(str, Enum):
    PENDING_EVALUATION = "pending_evaluation"
    EVALUATION_PASSED = "evaluation_passed"
    EVALUATION_FAILED = "evaluation_failed"
    NEEDS_MORE_EVIDENCE = "needs_more_evidence"
    IMPROVEMENT_REQUIRED = "improvement_required"
    BLOCKED_BY_QUALITY_GATE = "blocked_by_quality_gate"
    PENDING_HUMAN_APPROVAL = "pending_human_approval"


class ProvenanceKind(str, Enum):
    OBSERVATION = "observation"
    INTERPRETATION = "interpretation"
    HYPOTHESIS = "hypothesis"


class ObservationKind(str, Enum):
    VIDEO_METADATA = "video_metadata"
    SCENE_BOUNDARY = "scene_boundary"
    FRAME_SAMPLE = "frame_sample"
    MOTION = "motion"
    VISUAL_REPETITION = "visual_repetition"
    VISUAL_SEMANTICS = "visual_semantics"
    AUDIO_SIGNAL = "audio_signal"
    SPEECH_TRANSCRIPT = "speech_transcript"
    CAPTION_LAYOUT = "caption_layout"
    AUDIO_VISUAL_SYNC = "audio_visual_sync"
    FACTUAL_VERIFICATION = "factual_verification"


class MeasurementMethod(str, Enum):
    FFMPEG_PROBE = "ffmpeg_probe"
    PILLOW_ROI_DIFF = "pillow_roi_diff"
    PILLOW_FRAME_HASH = "pillow_frame_hash"
    FFMPEG_AUDIO_SIGNAL = "ffmpeg_audio_signal"
    WAV_SIGNAL = "wav_signal"
    EVIDENCE_GRAPH = "evidence_graph"
    RULE_BASED_LAYOUT = "rule_based_layout"
    ASR_TRANSCRIPTION = "asr_transcription"
    VLM_FRAME_INSPECTION = "vlm_frame_inspection"
    HUMAN_REVIEW = "human_review"


DETERMINISTIC_METHODS = frozenset(
    {
        MeasurementMethod.FFMPEG_PROBE,
        MeasurementMethod.PILLOW_ROI_DIFF,
        MeasurementMethod.PILLOW_FRAME_HASH,
        MeasurementMethod.FFMPEG_AUDIO_SIGNAL,
        MeasurementMethod.WAV_SIGNAL,
        MeasurementMethod.EVIDENCE_GRAPH,
        MeasurementMethod.RULE_BASED_LAYOUT,
    }
)
MODEL_METHODS = frozenset(
    {
        MeasurementMethod.ASR_TRANSCRIPTION,
        MeasurementMethod.VLM_FRAME_INSPECTION,
    }
)


def _check_finite(value: float | int | str | bool, field_name: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")


class EvidenceObservation(StrictContract):
    observation_id: str = Field(pattern=r"^obs_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    provenance: Literal[ProvenanceKind.OBSERVATION] = ProvenanceKind.OBSERVATION
    source: ObservationSource
    method: MeasurementMethod
    kind: ObservationKind
    video_id: str = Field(min_length=1, max_length=160)
    artifact_sha256: str = Field(pattern=r"^([0-9a-f]{16}|[0-9a-f]{64})$")
    start_seconds: float = Field(ge=0.0, le=86400.0)
    end_seconds: float | None = Field(default=None, ge=0.0, le=86400.0)
    scene_index: int | None = Field(default=None, ge=0, le=100)
    metric: str = Field(min_length=1, max_length=80)
    value: float | int | str | bool
    unit: str | None = Field(default=None, max_length=30)
    detail: str = Field(default="", max_length=1000)
    producer: str = Field(min_length=1, max_length=120)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_observation(self) -> "EvidenceObservation":
        if self.end_seconds is not None and self.end_seconds < self.start_seconds:
            raise ValueError("end_seconds must be >= start_seconds")
        _check_finite(self.value, "value")
        if self.source == ObservationSource.DETERMINISTIC and self.method not in DETERMINISTIC_METHODS:
            raise ValueError(f"Method '{self.method}' is not a deterministic measurement")
        if self.source == ObservationSource.MODEL and self.method not in MODEL_METHODS:
            raise ValueError(f"Method '{self.method}' is not a model interpretation")
        if self.method in MODEL_METHODS and self.source != ObservationSource.MODEL:
            raise ValueError(f"Method '{self.method}' must be tagged as model_interpretation")
        if self.method == MeasurementMethod.HUMAN_REVIEW and self.source != ObservationSource.HUMAN:
            raise ValueError("human_review observations must be tagged as human_assessment")
        if self.source == ObservationSource.HUMAN and self.method != MeasurementMethod.HUMAN_REVIEW:
            raise ValueError("human_assessment observations must use method='human_review'")
        return self


class EvaluationInterpretation(StrictContract):
    interpretation_id: str = Field(pattern=r"^int_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    provenance: Literal[ProvenanceKind.INTERPRETATION] = ProvenanceKind.INTERPRETATION
    dimension: EvaluationDimension
    observation_ids: list[str] = Field(min_length=1, max_length=50)
    statement: str = Field(min_length=5, max_length=1200)
    evaluator_id: str = Field(min_length=1, max_length=120)
    confidence: float = Field(ge=0.0, le=1.0)


class ImprovementHypothesis(StrictContract):
    hypothesis_id: str = Field(pattern=r"^hyp_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    provenance: Literal[ProvenanceKind.HYPOTHESIS] = ProvenanceKind.HYPOTHESIS
    weakness_id: str = Field(min_length=3, max_length=100)
    observation_ids: list[str] = Field(min_length=1, max_length=50)
    statement: str = Field(min_length=5, max_length=1000)
    expected_impact: float = Field(ge=0.0, le=10.0)
    confidence: float = Field(ge=0.0, le=1.0)


class EvaluationCriterion(StrictContract):
    criterion_id: str = Field(pattern=r"^crit_[a-z0-9_]{2,60}$")
    dimension: EvaluationDimension
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=600)
    weight: float = Field(gt=0.0, le=1.0)
    behavioral_anchors: dict[str, str]
    required_observation_kinds: list[ObservationKind] = Field(min_length=1)
    is_critical_gate: bool = False
    min_confidence: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_anchors(self) -> "EvaluationCriterion":
        if set(self.behavioral_anchors) != set(SCORE_BANDS):
            raise ValueError(f"behavioral_anchors must define exactly these bands: {SCORE_BANDS}")
        for band, text in self.behavioral_anchors.items():
            if len(text.strip()) < 10:
                raise ValueError(f"Anchor '{band}' must contain a behavioral description")
        return self


class EvaluationProfile(StrictContract):
    profile_id: str = Field(pattern=r"^[a-z0-9_]{2,60}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    content_pillar: ContentPillar | None = None
    description: str = Field(min_length=10, max_length=500)
    dimension_weights: dict[EvaluationDimension, float]
    emphasis_notes: dict[EvaluationDimension, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_weights(self) -> "EvaluationProfile":
        if set(self.dimension_weights) != set(EvaluationDimension):
            raise ValueError("Profile must assign a weight to every EvaluationDimension")
        for dim, weight in self.dimension_weights.items():
            if not (0.0 < weight <= 1.0) or not math.isfinite(weight):
                raise ValueError(f"Invalid weight for {dim}: {weight}")
        if abs(sum(self.dimension_weights.values()) - 1.0) > 1e-4:
            raise ValueError("Profile dimension_weights must sum to 1.0")
        return self


class EvaluationRubric(StrictContract):
    rubric_id: str = Field(pattern=r"^[a-z0-9_]{2,60}$")
    rubric_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    criteria: list[EvaluationCriterion] = Field(min_length=12, max_length=12)
    profiles: dict[str, EvaluationProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_rubric(self) -> "EvaluationRubric":
        dims = [c.dimension for c in self.criteria]
        if len(set(dims)) != len(dims) or set(dims) != set(EvaluationDimension):
            raise ValueError("Rubric must define each of the 12 EvaluationDimensions exactly once")
        ids = [c.criterion_id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate criterion_id in rubric")
        for key, profile in self.profiles.items():
            if key != profile.profile_id:
                raise ValueError(f"Profile key '{key}' does not match profile_id '{profile.profile_id}'")
        return self

    def get_profile(self, profile_id: str) -> EvaluationProfile:
        if profile_id not in self.profiles:
            raise KeyError(f"Unknown evaluation profile '{profile_id}'")
        return self.profiles[profile_id]

    def creative_score(
        self, profile_id: str, scores: dict[EvaluationDimension, float | None]
    ) -> float | None:
        profile = self.get_profile(profile_id)
        weighted = 0.0
        total_weight = 0.0
        for dim in CREATIVE_DIMENSIONS:
            val = scores.get(dim)
            if val is None:
                continue
            if not (0.0 <= val <= 10.0):
                raise ValueError(f"Score for {dim} out of range: {val}")
            w = profile.dimension_weights[dim]
            weighted += w * val
            total_weight += w
        if total_weight == 0.0:
            return None
        return round(weighted / total_weight, 2)

    def factual_score(self, scores: dict[EvaluationDimension, float | None]) -> float | None:
        val = scores.get(EvaluationDimension.FACTUAL_RELIABILITY)
        if val is None:
            return None
        if not (0.0 <= val <= 10.0):
            raise ValueError(f"Factual score out of range: {val}")
        return round(val, 2)


class EvaluationContext(StrictContract):
    context_id: str = Field(pattern=r"^ctx_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    video_id: str = Field(min_length=1, max_length=160)
    version: int = Field(ge=1, le=100)
    topic: str = Field(min_length=3, max_length=300)
    objective: str = Field(min_length=5, max_length=500)
    target_audience: str = Field(min_length=3, max_length=300)
    content_pillar: ContentPillar | None = None
    profile_id: str = Field(min_length=2, max_length=60)
    target_duration_seconds: float = Field(gt=0.0, le=600.0)
    intended_emotional_effect: str = Field(min_length=3, max_length=300)
    creative_direction: str = Field(min_length=3, max_length=600)
    script_text: str = Field(default="", max_length=20000)
    transcript_text: str | None = Field(default=None, max_length=20000)
    video_ref: str = Field(min_length=1, max_length=1000)
    audio_ref: str | None = Field(default=None, max_length=1000)
    artifact_sha256: str = Field(pattern=r"^([0-9a-f]{16}|[0-9a-f]{64})$")
    research_summary: str | None = Field(default=None, max_length=2000)
    verified_claims: list[str] = Field(default_factory=list, max_length=50)
    rubric_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    constraints: list[str] = Field(default_factory=list, max_length=50)
    video_duration_seconds: float | None = Field(default=None, gt=0.0)
    video_width: int | None = Field(default=None, gt=0)
    video_height: int | None = Field(default=None, gt=0)
    video_fps: float | None = Field(default=None, gt=0.0)
    scene_boundaries: list[tuple[float, float]] = Field(default_factory=list)
    narration_provider: str | None = Field(default=None, max_length=120)
    caption_metadata: list[dict[str, str | int | float]] = Field(default_factory=list, max_length=100)
    require_narration: bool = False
    missing_information: list[str] = Field(default_factory=list, max_length=50)


class EvaluatorConfig(StrictContract):
    evaluator_id: str = Field(min_length=2, max_length=120)
    role: Literal["primary", "auditor", "deterministic", "human"]
    provider: str = Field(default="local", min_length=1, max_length=80)
    model_name: str | None = Field(default=None, max_length=120)
    prompt_version: str = Field(default=EVALUATION_SCHEMA_VERSION, max_length=30)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    available: bool = True


class EvaluatedWeakness(StrictContract):
    weakness_id: str = Field(pattern=r"^w[_-][A-Za-z0-9_-]{1,80}$")
    dimension: EvaluationDimension
    description: str = Field(min_length=5, max_length=1000)
    severity: WeaknessSeverity
    observation_ids: list[str] = Field(min_length=1, max_length=50)
    interpretation_ids: list[str] = Field(default_factory=list, max_length=50)
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    scene_index: int | None = Field(default=None, ge=0)
    owner_component: OwnerComponent
    source: ObservationSource
    is_speculative: bool = False
    recommended_correction: str = Field(min_length=5, max_length=1000)
    hypothesis: ImprovementHypothesis | None = None

    @model_validator(mode="after")
    def _validate_window(self) -> "EvaluatedWeakness":
        if self.start_seconds is not None and self.end_seconds is not None and self.end_seconds < self.start_seconds:
            raise ValueError("Weakness end_seconds must be >= start_seconds")
        if self.hypothesis is not None and self.hypothesis.weakness_id != self.weakness_id:
            raise ValueError("Hypothesis weakness_id must match the parent weakness")
        return self


class FindingState(str, Enum):
    EVALUATED = "evaluated"
    NOT_EVALUATED = "not_evaluated"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    EVALUATION_ERROR = "evaluation_error"


class EvaluationFinding(StrictContract):
    finding_id: str = Field(pattern=r"^find_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    dimension: EvaluationDimension
    state: FindingState = FindingState.EVALUATED
    score: float | None = Field(default=None, ge=0.0, le=10.0)
    abstained: bool = False
    abstention_reason: str | None = Field(default=None, max_length=500)
    explanation: str = Field(default="", max_length=2000)
    observation_ids: list[str] = Field(default_factory=list, max_length=100)
    interpretations: list[EvaluationInterpretation] = Field(default_factory=list, max_length=20)
    confidence: float = Field(ge=0.0, le=1.0)
    source: ObservationSource
    limitations: list[str] = Field(default_factory=list, max_length=20)
    weaknesses: list[EvaluatedWeakness] = Field(default_factory=list, max_length=30)
    recommended_corrections: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="before")
    @classmethod
    def _infer_state(cls, data):
        if isinstance(data, dict) and "state" not in data and data.get("abstained"):
            data = {**data, "state": FindingState.INSUFFICIENT_EVIDENCE}
        return data

    @model_validator(mode="after")
    def _validate_finding(self) -> "EvaluationFinding":
        if self.state == FindingState.EVALUATED:
            if self.abstained or self.score is None:
                raise ValueError("Evaluated findings must set abstained=False and provide a score")
            if len(self.explanation.strip()) < 5:
                raise ValueError("Evaluated findings require an explanation")
            if not self.observation_ids:
                raise ValueError("Evaluated findings must cite supporting observations")
        else:
            if not self.abstained or self.score is not None or not self.abstention_reason:
                raise ValueError("Non-evaluated findings must set abstained=True, score=None, and an abstention_reason")
        if self.dimension in CREATIVE_DIMENSIONS and self.source == ObservationSource.DETERMINISTIC:
            raise ValueError("Creative dimension judgments cannot be tagged as deterministic measurements")
        return self


class CriticalFailureCategory(str, Enum):
    FACTUAL = "factual"
    TECHNICAL = "technical"
    POLICY = "policy"


class VerificationAuthority(str, Enum):
    DETERMINISTIC_MEASUREMENT = "deterministic_measurement"
    EVIDENCE_GRAPH = "evidence_graph"
    HUMAN_REVIEW = "human_review"
    AI_ASSERTION = "ai_assertion"


class CriticalFailure(StrictContract):
    failure_id: str = Field(pattern=r"^cf_[A-Za-z0-9_-]{2,80}$")
    category: CriticalFailureCategory
    code: str = Field(min_length=2, max_length=80)
    description: str = Field(min_length=5, max_length=1000)
    observation_ids: list[str] = Field(min_length=1, max_length=50)
    verified_by: VerificationAuthority
    statement_verification: StatementVerification | None = None
    blocks_automatically: bool = False

    @model_validator(mode="after")
    def _validate_blocking_authority(self) -> "CriticalFailure":
        if not self.blocks_automatically:
            return self
        if self.verified_by == VerificationAuthority.AI_ASSERTION:
            raise ValueError("An unverified AI assertion cannot automatically block a video")
        if self.category == CriticalFailureCategory.FACTUAL:
            if self.verified_by not in (VerificationAuthority.EVIDENCE_GRAPH, VerificationAuthority.HUMAN_REVIEW):
                raise ValueError("Factual blocking requires EvidenceGraph or human verification")
            if self.statement_verification is not None and self.statement_verification.supported:
                raise ValueError("Cannot block on a statement that EvidenceGraph marked as supported")
        elif self.category == CriticalFailureCategory.TECHNICAL:
            if self.verified_by != VerificationAuthority.DETERMINISTIC_MEASUREMENT:
                raise ValueError("Automatic technical blocking requires deterministic measurement")
        elif self.verified_by not in (VerificationAuthority.DETERMINISTIC_MEASUREMENT, VerificationAuthority.HUMAN_REVIEW):
            raise ValueError("Automatic policy blocking requires deterministic or human verification")
        return self


class EvaluationDisagreement(StrictContract):
    disagreement_id: str = Field(pattern=r"^dis_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    dimension: EvaluationDimension
    primary_finding_id: str = Field(min_length=3, max_length=100)
    auditor_finding_id: str = Field(min_length=3, max_length=100)
    primary_score: float | None = Field(default=None, ge=0.0, le=10.0)
    auditor_score: float | None = Field(default=None, ge=0.0, le=10.0)
    kind: Literal["score_contradiction", "critical_flag_conflict", "missing_evidence", "gate_conflict"]
    severity: WeaknessSeverity
    observation_ids: list[str] = Field(min_length=1, max_length=50)
    requested_observations: list[ObservationKind] = Field(default_factory=list)
    resolution: Literal[
        "unresolved", "needs_more_evidence", "primary_upheld", "auditor_upheld", "escalated_to_human"
    ] = "unresolved"


class TrackScores(StrictContract):
    factual_integrity: float | None = Field(default=None, ge=0.0, le=10.0)
    technical_correctness: float | None = Field(default=None, ge=0.0, le=10.0)
    creative_quality: float | None = Field(default=None, ge=0.0, le=10.0)
    predicted_audience_potential: float | None = Field(default=None, ge=0.0, le=10.0)
    is_virality_prediction: Literal[False] = False
    observed_audience_performance: float | None = Field(default=None, ge=0.0, le=10.0)


class EvaluationReport(StrictContract):
    report_id: str = Field(pattern=r"^eval_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    context_id: str = Field(min_length=3, max_length=100)
    video_id: str = Field(min_length=1, max_length=160)
    version: int = Field(ge=1, le=100)
    duration_seconds: float = Field(gt=0.0, le=86400.0)
    rubric_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    profile_id: str = Field(min_length=2, max_length=60)
    evaluator: EvaluatorConfig
    observations: list[EvidenceObservation] = Field(min_length=1, max_length=2000)
    findings: list[EvaluationFinding] = Field(default_factory=list, max_length=12)
    critical_failures: list[CriticalFailure] = Field(default_factory=list, max_length=50)
    track_scores: TrackScores = Field(default_factory=TrackScores)
    disagreements: list[EvaluationDisagreement] = Field(default_factory=list, max_length=50)
    missing_evidence: list[ObservationKind] = Field(default_factory=list)
    capabilities_unavailable: list[str] = Field(default_factory=list, max_length=50)
    decision_state: EvaluationDecisionState = EvaluationDecisionState.PENDING_EVALUATION
    publish_status: Literal["pending_human_approval", "blocked_by_quality_gate"] = "pending_human_approval"
    created_at: str = Field(min_length=10, max_length=60)

    @model_validator(mode="after")
    def _validate_report_integrity(self) -> "EvaluationReport":
        obs_by_id: dict[str, EvidenceObservation] = {}
        for obs in self.observations:
            if obs.observation_id in obs_by_id:
                raise ValueError(f"Duplicate observation_id '{obs.observation_id}'")
            obs_by_id[obs.observation_id] = obs
            if obs.start_seconds > self.duration_seconds + TIMESTAMP_TOLERANCE_SECONDS or (
                obs.end_seconds is not None and obs.end_seconds > self.duration_seconds + TIMESTAMP_TOLERANCE_SECONDS
            ):
                raise ValueError(
                    f"Observation '{obs.observation_id}' timestamp exceeds video duration ({self.duration_seconds}s)"
                )

        def require_obs(ids: list[str], owner: str) -> None:
            for oid in ids:
                if oid not in obs_by_id:
                    raise ValueError(f"{owner} references unknown observation_id '{oid}'")

        finding_ids: set[str] = set()
        finding_dims: set[EvaluationDimension] = set()
        for finding in self.findings:
            if finding.finding_id in finding_ids:
                raise ValueError(f"Duplicate finding_id '{finding.finding_id}'")
            finding_ids.add(finding.finding_id)
            if finding.dimension in finding_dims:
                raise ValueError(f"Duplicate finding for dimension '{finding.dimension}'")
            finding_dims.add(finding.dimension)
            require_obs(finding.observation_ids, finding.finding_id)
            for interp in finding.interpretations:
                if interp.dimension != finding.dimension:
                    raise ValueError("Interpretation dimension must match its finding")
                require_obs(interp.observation_ids, interp.interpretation_id)
            for weakness in finding.weaknesses:
                if weakness.dimension != finding.dimension:
                    raise ValueError("Weakness dimension must match its finding")
                require_obs(weakness.observation_ids, weakness.weakness_id)
                if weakness.source == ObservationSource.DETERMINISTIC and not any(
                    obs_by_id[oid].source == ObservationSource.DETERMINISTIC for oid in weakness.observation_ids
                ):
                    raise ValueError(
                        f"Weakness '{weakness.weakness_id}' claims deterministic source without a deterministic observation"
                    )
                if weakness.hypothesis is not None:
                    require_obs(weakness.hypothesis.observation_ids, weakness.hypothesis.hypothesis_id)

        for failure in self.critical_failures:
            require_obs(failure.observation_ids, failure.failure_id)
            if failure.blocks_automatically and failure.verified_by == VerificationAuthority.DETERMINISTIC_MEASUREMENT:
                if not any(
                    obs_by_id[oid].source == ObservationSource.DETERMINISTIC for oid in failure.observation_ids
                ):
                    raise ValueError(
                        f"Critical failure '{failure.failure_id}' lacks a deterministic observation"
                    )

        for dis in self.disagreements:
            require_obs(dis.observation_ids, dis.disagreement_id)
            if dis.kind == "score_contradiction" and dis.primary_score is not None and dis.auditor_score is not None:
                if abs(dis.primary_score - dis.auditor_score) < 1.0:
                    raise ValueError("score_contradiction requires a score delta of at least 1.0")

        auto_blocked = any(cf.blocks_automatically for cf in self.critical_failures)
        if self.decision_state == EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE:
            if not auto_blocked:
                raise ValueError("blocked_by_quality_gate requires at least one verified auto-blocking critical failure")
            if self.publish_status != "blocked_by_quality_gate":
                raise ValueError("blocked_by_quality_gate must set publish_status='blocked_by_quality_gate'")
        elif self.publish_status == "blocked_by_quality_gate" and not auto_blocked:
            raise ValueError("publish_status cannot be blocked_by_quality_gate without a verified blocking failure")

        if self.decision_state == EvaluationDecisionState.EVALUATION_PASSED:
            if auto_blocked:
                raise ValueError("evaluation_passed cannot coexist with an auto-blocking critical failure")
            if any(
                d.severity in (WeaknessSeverity.MAJOR, WeaknessSeverity.CRITICAL) and d.resolution == "unresolved"
                for d in self.disagreements
            ):
                raise ValueError("evaluation_passed cannot coexist with unresolved major/critical disagreements")
        return self


class VerificationOperator(str, Enum):
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"
    EQ = "eq"
    NEQ = "neq"


class VerificationCriterion(StrictContract):
    criterion_id: str = Field(pattern=r"^vc_[A-Za-z0-9_-]{2,80}$")
    description: str = Field(min_length=5, max_length=500)
    observation_kind: ObservationKind
    metric: str = Field(min_length=1, max_length=80)
    operator: VerificationOperator
    threshold: float | int | str | bool
    scene_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_threshold(self) -> "VerificationCriterion":
        _check_finite(self.threshold, "threshold")
        if self.operator in (VerificationOperator.LT, VerificationOperator.LTE, VerificationOperator.GT, VerificationOperator.GTE):
            if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
                raise ValueError("Numeric comparison operators require a numeric threshold")
        return self


class ImprovementTask(StrictContract):
    task_id: str = Field(pattern=r"^task_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    weakness_id: str = Field(min_length=3, max_length=100)
    problem_description: str = Field(min_length=5, max_length=1000)
    observation_ids: list[str] = Field(min_length=1, max_length=50)
    hypothesis: ImprovementHypothesis
    severity: WeaknessSeverity
    confidence: float = Field(ge=0.0, le=1.0)
    expected_impact: float = Field(ge=0.0, le=10.0)
    estimated_cost_usd: float = Field(ge=0.0, le=1000.0)
    estimated_latency_seconds: float = Field(ge=0.0, le=86400.0)
    owner_component: OwnerComponent
    target_assets: list[str] = Field(min_length=1, max_length=50)
    preserve_assets: list[str] = Field(default_factory=list, max_length=100)
    regeneration_scope: Literal[
        "none", "script_beat", "visual_prompt", "scene_image", "voiceover_segment", "motion_profile", "full_audio", "reassemble"
    ]
    depends_on: list[str] = Field(default_factory=list, max_length=50)
    verification_criteria: list[VerificationCriterion] = Field(min_length=1, max_length=20)

    @property
    def priority_score(self) -> float:
        severity_weight = {WeaknessSeverity.CRITICAL: 3.0, WeaknessSeverity.MAJOR: 2.0, WeaknessSeverity.MINOR: 1.0}[
            self.severity
        ]
        raw = severity_weight * self.expected_impact * max(0.1, self.confidence) / (1.0 + self.estimated_cost_usd)
        return round(raw, 3)


class ImprovementPlan(StrictContract):
    plan_id: str = Field(pattern=r"^plan_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    video_id: str = Field(min_length=1, max_length=160)
    base_report_id: str = Field(min_length=3, max_length=100)
    base_version: int = Field(ge=1)
    target_version: int = Field(ge=2)
    tasks: list[ImprovementTask] = Field(min_length=1, max_length=30)
    preserved_assets: list[str] = Field(default_factory=list, max_length=200)
    created_at: str = Field(min_length=10, max_length=60)

    @model_validator(mode="after")
    def _validate_plan(self) -> "ImprovementPlan":
        if self.target_version <= self.base_version:
            raise ValueError("target_version must be greater than base_version")
        ids = [t.task_id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate task_id in ImprovementPlan")
        for task in self.tasks:
            if task.hypothesis.weakness_id != task.weakness_id:
                raise ValueError("Task hypothesis must reference the same weakness_id")
            unknown = [t for t in task.depends_on if t not in ids or t == task.task_id]
            if unknown:
                raise ValueError(f"Task '{task.task_id}' has invalid depends_on entries: {unknown}")
        return self


class HumanReview(StrictContract):
    review_id: str = Field(pattern=r"^rev_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    video_id: str = Field(min_length=1, max_length=160)
    version: int = Field(ge=1)
    report_id: str = Field(min_length=3, max_length=100)
    reviewer_id: str | None = Field(default=None, max_length=120)
    review_status: Literal["pending", "completed"] = "pending"
    dimension_scores: dict[EvaluationDimension, float] = Field(default_factory=dict)
    creative_quality_rating: float | None = Field(default=None, ge=0.0, le=10.0)
    confirmed_weakness_ids: list[str] = Field(default_factory=list)
    rejected_weakness_ids: list[str] = Field(default_factory=list)
    confirmed_critical_codes: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)
    approved: bool | None = None
    notes: str = Field(default="", max_length=2000)
    created_at: str = Field(min_length=10, max_length=60)

    @model_validator(mode="after")
    def _validate_review(self) -> "HumanReview":
        for dim, score in self.dimension_scores.items():
            if not (0.0 <= score <= 10.0):
                raise ValueError(f"Human score for {dim} out of range: {score}")
        if self.review_status == "pending":
            if (
                self.dimension_scores
                or self.approved is not None
                or self.creative_quality_rating is not None
                or self.confirmed_critical_codes
            ):
                raise ValueError("Pending human reviews cannot contain human judgments")
        else:
            if not self.reviewer_id or self.creative_quality_rating is None or self.approved is None:
                raise ValueError("Completed human reviews require reviewer_id, creative_quality_rating, and approved")
        return self


class BenchmarkCategory(str, Enum):
    STRONG = "strong"
    WEAK = "weak"
    STATIC_VISUALS = "static_visuals"
    POOR_STORYTELLING = "poor_storytelling"
    WEAK_HOOK = "weak_hook"
    NARRATION_VISUAL_MISMATCH = "narration_visual_mismatch"
    CAPTION_PROBLEMS = "caption_problems"
    AUDIO_PROBLEMS = "audio_problems"
    UNSUPPORTED_FACTUAL_CLAIMS = "unsupported_factual_claims"
    INTENTIONAL_ARTISTIC_REPETITION = "intentional_artistic_repetition"


class EvaluationBenchmarkItem(StrictContract):
    item_id: str = Field(pattern=r"^bench_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    title: str = Field(min_length=3, max_length=200)
    source_kind: Literal["agentos_output", "external_permitted", "synthetic_controlled"]
    categories: list[BenchmarkCategory] = Field(min_length=1)
    context: EvaluationContext
    expected_critical_codes: list[str] = Field(default_factory=list)
    intentional_artistic_repetition: bool = False
    human_review: HumanReview | None = None

    @model_validator(mode="after")
    def _validate_item(self) -> "EvaluationBenchmarkItem":
        if self.human_review is not None and self.human_review.video_id != self.context.video_id:
            raise ValueError("Benchmark human_review video_id must match context.video_id")
        return self


class EvaluatorRunRecord(StrictContract):
    run_id: str = Field(pattern=r"^run_[A-Za-z0-9_-]{2,80}$")
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    evaluator_id: str = Field(min_length=2, max_length=120)
    model_name: str | None = Field(default=None, max_length=120)
    rubric_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    item_id: str = Field(min_length=3, max_length=100)
    report_id: str = Field(min_length=3, max_length=100)
    scores: dict[EvaluationDimension, float | None] = Field(default_factory=dict)
    critical_codes: list[str] = Field(default_factory=list)
    pairwise_choice: Literal["A", "B", "tie"] | None = None
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)


class CalibrationBin(StrictContract):
    lower_bound: float = Field(ge=0.0, le=1.0)
    upper_bound: float = Field(ge=0.0, le=1.0)
    sample_count: int = Field(ge=0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    empirical_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)


class EvaluatorReliabilityReport(StrictContract):
    schema_version: str = Field(default=EVALUATION_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    rubric_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    model_names: list[str] = Field(default_factory=list)
    total_runs: int = Field(ge=0)
    human_reviewed_items: int = Field(ge=0)
    repeated_run_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    human_ai_score_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    false_positives: int = Field(default=0, ge=0)
    false_negatives: int = Field(default=0, ge=0)
    critical_failure_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    pairwise_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    calibration_status: Literal["uncalibrated_no_human_labels", "calibrated"]
    total_cost_usd: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_calibration_claim(self) -> "EvaluatorReliabilityReport":
        if self.human_reviewed_items == 0:
            if self.calibration_status != "uncalibrated_no_human_labels":
                raise ValueError("Cannot claim calibration without completed human-reviewed labels")
            if self.human_ai_score_agreement is not None or self.critical_failure_recall is not None:
                raise ValueError("Human-agreement and recall metrics require completed human reviews")
            if any(b.empirical_accuracy is not None for b in self.calibration_bins):
                raise ValueError("Empirical calibration bins require completed human reviews")
        return self
