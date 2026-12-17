from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ObservationSource(str, Enum):
    DETERMINISTIC = "deterministic_measurement"
    MODEL = "model_interpretation"
    HUMAN = "human_assessment"


class CreativeOutcome(str, Enum):
    APPROVED = "APPROVED"
    NEEDS_REVISION = "NEEDS_REVISION"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"
    FAILED = "FAILED"


class WeaknessSeverity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class OwnerComponent(str, Enum):
    RESEARCH_AGENT = "research_agent"
    SCRIPT_AGENT = "script_agent"
    PRODUCTION_AGENT = "production_agent"
    TTS_SERVICE = "tts_service"
    RENDERER = "renderer"


class EvidenceTier(str, Enum):
    INTERNAL_EVALUATION = "internal_creative_evaluation"
    HUMAN_FEEDBACK = "human_creative_feedback"
    AUDIENCE_PERFORMANCE = "real_audience_performance"


class LessonStatus(str, Enum):
    HYPOTHESIS = "hypothesis"
    TESTING = "testing"
    ESTABLISHED = "established"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class CapabilityReport(BaseModel):
    name: str
    available: bool
    detail: str


class FrameSample(BaseModel):
    timestamp: float = Field(ge=0.0)
    luma_mean: float = Field(ge=0.0, le=255.0)
    luma_std: float = Field(ge=0.0)
    center_diff: float = Field(ge=0.0)
    full_diff: float = Field(ge=0.0)


class SceneSegment(BaseModel):
    scene_index: int = Field(ge=0)
    beat_id: str
    beat_type: str = "unknown"
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    caption: str = ""
    narration: str = ""
    mean_center_diff: float = Field(default=0.0, ge=0.0)
    frozen_seconds: float = Field(default=0.0, ge=0.0)
    is_repetitive_of: list[int] = Field(default_factory=list)
    keyframe_path: str | None = None
    sharpness_score: float | None = Field(default=None, ge=0.0)


class FrozenInterval(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    scene_index: int | None = None


class BlankInterval(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    kind: str = Field(pattern=r"^(black|blank)$")


class RepeatedScenePair(BaseModel):
    scene_a: int = Field(ge=0)
    scene_b: int = Field(ge=0)
    similarity: float = Field(ge=0.0, le=1.0)


class AudioAnalysis(BaseModel):
    has_audio_stream: bool
    duration_seconds: float = Field(default=0.0, ge=0.0)
    mean_volume_db: float | None = None
    max_volume_db: float | None = None
    clipping_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    silence_intervals: list[tuple[float, float]] = Field(default_factory=list)
    speech_band_ratio: float | None = Field(default=None, ge=0.0)
    envelope_modulation: float | None = Field(default=None, ge=0.0)
    speech_detected: bool = False
    narration_status: str = Field(default="unknown")
    source: ObservationSource = ObservationSource.DETERMINISTIC
    details: str = ""


class FrameInterpretation(BaseModel):
    timestamp: float = Field(ge=0.0)
    scene_index: int | None = None
    description: str
    scene_relevance_score: float | None = Field(default=None, ge=0.0, le=10.0)
    emotional_tone: str | None = None
    model_name: str
    source: ObservationSource = ObservationSource.MODEL


class TranscriptSegment(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    text: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_order(self) -> "TranscriptSegment":
        if self.end_seconds < self.start_seconds:
            raise ValueError("Transcript segment end_seconds must be >= start_seconds")
        return self


class TranscriptResult(BaseModel):
    text: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    language: str | None = None
    provider: str = "unknown"
    dropped_segments: int = Field(default=0, ge=0)
    source: ObservationSource = ObservationSource.MODEL


class CaptionCheck(BaseModel):
    scene_index: int = Field(ge=0)
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    text: str = ""
    word_count: int = Field(default=0, ge=0)
    char_count: int = Field(default=0, ge=0)
    words_per_minute: float | None = Field(default=None, ge=0.0)
    chars_per_second: float | None = Field(default=None, ge=0.0)
    reading_speed_ok: bool | None = None
    length_ok: bool | None = None
    safe_zone_ok: bool | None = None
    safe_zone_source: str = "unavailable"
    transcript_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    full_transcript_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    speech_in_window_seconds: float | None = Field(default=None, ge=0.0)
    issues: list[str] = Field(default_factory=list)


class VideoAnalysisReport(BaseModel):
    analysis_id: str
    video_id: str
    video_path: str
    duration_seconds: float = Field(ge=0.0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    fps: float = Field(ge=0.0)
    video_codec: str = "unknown"
    audio_codec: str | None = None
    file_size_bytes: int = Field(default=0, ge=0)
    sha256: str = ""
    capabilities: list[CapabilityReport] = Field(default_factory=list)
    capabilities_unavailable: list[str] = Field(default_factory=list)
    frames_sampled: int = Field(default=0, ge=0)
    scenes: list[SceneSegment] = Field(default_factory=list)
    frozen_intervals: list[FrozenInterval] = Field(default_factory=list)
    blank_intervals: list[BlankInterval] = Field(default_factory=list)
    repeated_scenes: list[RepeatedScenePair] = Field(default_factory=list)
    opening_luma: float | None = Field(default=None, ge=0.0, le=255.0)
    opening_center_diff: float | None = Field(default=None, ge=0.0)
    audio: AudioAnalysis
    transcript: TranscriptResult | None = None
    captions: list[CaptionCheck] = Field(default_factory=list)
    frame_interpretations: list[FrameInterpretation] = Field(default_factory=list)
    source: ObservationSource = ObservationSource.DETERMINISTIC
    created_at: str


class CreativeWeakness(BaseModel):
    weakness_id: str
    dimension: str
    description: str
    severity: WeaknessSeverity
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    scene_index: int | None = Field(default=None, ge=0)
    beat_id: str | None = None
    viewer_impact: str
    recommended_correction: str
    owner_component: OwnerComponent
    source: ObservationSource = ObservationSource.DETERMINISTIC
    is_speculative: bool = False


class SceneEvaluation(BaseModel):
    scene_index: int = Field(ge=0)
    beat_id: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    score: float = Field(ge=0.0, le=10.0)
    visual_change_score: float = Field(ge=0.0, le=10.0)
    issues: list[str] = Field(default_factory=list)
    notes: str = ""


class RetentionRiskPoint(BaseModel):
    timestamp: float = Field(ge=0.0)
    scene_index: int | None = None
    reason: str
    severity: WeaknessSeverity
    source: ObservationSource = ObservationSource.DETERMINISTIC


class CreativeEvaluation(BaseModel):
    video_id: str
    evaluation_id: str
    version: int = Field(default=1, ge=1)
    overall_score: float = Field(ge=0.0, le=10.0)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    dimension_sources: dict[str, ObservationSource] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[CreativeWeakness] = Field(default_factory=list)
    critical_issues: list[str] = Field(default_factory=list)
    scene_evaluations: list[SceneEvaluation] = Field(default_factory=list)
    hook_evaluation: dict[str, Any] = Field(default_factory=dict)
    retention_risk_points: list[RetentionRiskPoint] = Field(default_factory=list)
    audio_evaluation: dict[str, Any] = Field(default_factory=dict)
    payoff_evaluation: dict[str, Any] = Field(default_factory=dict)
    evidence_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    factual_integrity: dict[str, Any] = Field(default_factory=dict)
    evaluation_method: str
    capabilities_unavailable: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    improvement_priority: list[str] = Field(default_factory=list)
    policy_outcome: CreativeOutcome
    created_at: str


class PlannedAction(BaseModel):
    action_id: str
    action_type: str = Field(
        pattern=r"^(review_facts|revise_script_beat|revise_visual_prompt|regenerate_scene|regenerate_voiceover|adjust_motion_profile|render_video)$"
    )
    owner_component: OwnerComponent
    beat_indices: list[int] = Field(default_factory=list)
    instruction: str
    problem: str = ""
    expected_benefit: str = ""
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    addresses_weakness_ids: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    priority: int = Field(default=2, ge=1, le=3)


class RevisionPlan(BaseModel):
    plan_id: str
    video_id: str
    base_version: int = Field(ge=1)
    target_version: int = Field(ge=2)
    actions: list[PlannedAction] = Field(default_factory=list)
    invalidated_assets: list[str] = Field(default_factory=list)
    preserved_assets: list[str] = Field(default_factory=list)
    expected_improvements: list[str] = Field(default_factory=list)
    created_at: str


class ScoreDelta(BaseModel):
    dimension: str
    before: float = Field(ge=0.0, le=10.0)
    after: float = Field(ge=0.0, le=10.0)
    delta: float


class VersionComparison(BaseModel):
    comparison_id: str
    video_id: str
    base_version: int = Field(ge=1)
    candidate_version: int = Field(ge=1)
    overall_before: float = Field(ge=0.0, le=10.0)
    overall_after: float = Field(ge=0.0, le=10.0)
    overall_delta: float
    dimension_deltas: list[ScoreDelta] = Field(default_factory=list)
    scene_deltas: list[dict[str, Any]] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    factual_integrity_preserved: bool = True
    technical_integrity_preserved: bool = True
    accepted: bool
    requires_human_review: bool = False
    stop_reason: str
    summary: str
    created_at: str


class CreativeLesson(BaseModel):
    lesson_id: str
    tier: EvidenceTier
    scope: str = Field(min_length=2, max_length=120)
    statement: str = Field(min_length=5, max_length=600)
    supporting_video_ids: list[str] = Field(default_factory=list)
    sample_size: int = Field(default=0, ge=0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: LessonStatus = LessonStatus.HYPOTHESIS
    human_note: str | None = None
    created_at: str
    updated_at: str
    history: list[dict[str, Any]] = Field(default_factory=list)


class CreativePolicy(BaseModel):
    min_overall_score: float = Field(default=7.0, ge=0.0, le=10.0)
    min_hook_score: float = Field(default=6.5, ge=0.0, le=10.0)
    min_first_second_score: float = Field(default=6.0, ge=0.0, le=10.0)
    min_visual_score: float = Field(default=6.0, ge=0.0, le=10.0)
    min_visual_variation_score: float = Field(default=6.0, ge=0.0, le=10.0)
    min_audio_score: float = Field(default=6.0, ge=0.0, le=10.0)
    min_story_progression_score: float = Field(default=6.0, ge=0.0, le=10.0)
    min_retention_structure_score: float = Field(default=6.0, ge=0.0, le=10.0)
    max_critical_issues: int = Field(default=0, ge=0)
    max_revision_attempts: int = Field(default=2, ge=0, le=5)
    max_scene_regenerations: int = Field(default=4, ge=0, le=20)
    require_narration: bool = False
    require_transcript_verification: bool = False
    min_revision_delta: float = Field(default=0.3, ge=0.0, le=5.0)
    max_dimension_regression: float = Field(default=1.0, ge=0.0, le=10.0)
    revision_wall_clock_seconds: float = Field(default=600.0, gt=5.0)
    static_min_seconds: float = Field(default=2.0, gt=0.2)
    static_diff_threshold: float = Field(default=0.35, ge=0.0)
    repeated_scene_similarity: float = Field(default=0.88, ge=0.5, le=1.0)
    min_memory_sample_size: int = Field(default=5, ge=1)
