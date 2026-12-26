from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ContentPillar(str, Enum):
    PSYCHOLOGY_DISCIPLINE = "psychology_discipline"
    AI_TECHNOLOGY_FUTURE = "ai_technology_future"
    SCIENCE_DISCOVERIES = "science_discoveries"


class HookType(str, Enum):
    CURIOSITY_QUESTION = "curiosity_question"
    MYTH_BUSTER = "myth_buster"
    SURPRISING_FACT = "surprising_fact"
    PERSONAL_STAKES = "personal_stakes"
    FUTURE_REVEAL = "future_reveal"
    CONTRARIAN_TRUTH = "contrarian_truth"


class SceneType(str, Enum):
    HOOK = "hook"
    LESSON = "lesson"
    CTA = "cta"


class Scene(BaseModel):
    scene_type: SceneType
    narration: str = Field(min_length=5, max_length=600)
    caption: str = Field(min_length=2, max_length=160)
    visual_prompt: str = Field(min_length=5, max_length=500)
    diagram_label: str | None = Field(default=None, max_length=60)
    duration_seconds: float = Field(default=8.0, ge=3.0, le=30.0)


class Storyboard(BaseModel):
    topic: str
    title: str = Field(min_length=3, max_length=100)
    scenes: list[Scene] = Field(min_length=3, max_length=6)
    hashtags: list[str] = Field(min_length=3, max_length=8)
    is_aigc: bool = True


class VideoCreateRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200)
    target_duration_seconds: int = Field(default=30, ge=15, le=90)


class VideoCreateResponse(BaseModel):
    storyboard: Storyboard
    video_path: str
    audio_path: str
    tts_provider: str


class LessonBeatType(str, Enum):
    HOOK = "hook"
    EXPLANATION = "explanation"
    EXAMPLE = "example"
    TAKEAWAY = "takeaway"


class LessonPlan(BaseModel):
    concept: str = Field(min_length=2, max_length=80)
    common_misconception: str = Field(min_length=5, max_length=220)
    plain_definition: str = Field(min_length=5, max_length=260)
    sensei_metaphor: str = Field(min_length=5, max_length=220)
    concrete_example: str = Field(min_length=5, max_length=300)
    key_takeaway: str = Field(min_length=5, max_length=200)
    diagram_steps: list[str] = Field(min_length=2, max_length=4)


class LessonBeat(BaseModel):
    beat_type: LessonBeatType
    narration: str = Field(min_length=5, max_length=600)
    caption: str = Field(min_length=2, max_length=120)
    visual_prompt: str = Field(min_length=10, max_length=500)
    diagram_label: str | None = Field(default=None, max_length=60)
    duration_seconds: float = Field(ge=2.0, le=30.0)


class LessonPackage(BaseModel):
    topic: str
    title: str = Field(min_length=3, max_length=100)
    concept: str = Field(min_length=2, max_length=80)
    lesson_number: int = Field(default=1, ge=1)
    beats: list[LessonBeat] = Field(min_length=3, max_length=6)
    poster_hook: str = Field(min_length=5, max_length=95)
    poster_takeaway: str = Field(min_length=5, max_length=140)
    diagram_steps: list[str] = Field(min_length=2, max_length=4)
    anime_background_prompt: str = Field(min_length=20, max_length=900)
    hashtags: list[str] = Field(min_length=3, max_length=8)
    is_aigc: bool = True
    content_pillar: ContentPillar | None = None
    hook_type: HookType | None = None
    target_duration_seconds: int | None = Field(default=None, ge=15, le=90)
    pattern_change_beat: int | None = Field(default=None, ge=1, le=6)

    @property
    def total_duration_seconds(self) -> float:
        return round(sum(beat.duration_seconds for beat in self.beats), 2)

    @property
    def full_narration(self) -> str:
        return " ".join(beat.narration.strip() for beat in self.beats)

    def to_storyboard(self) -> Storyboard:
        beat_to_scene = {
            LessonBeatType.HOOK: SceneType.HOOK,
            LessonBeatType.EXPLANATION: SceneType.LESSON,
            LessonBeatType.EXAMPLE: SceneType.LESSON,
            LessonBeatType.TAKEAWAY: SceneType.CTA,
        }
        scenes = [
            Scene(
                scene_type=beat_to_scene[beat.beat_type],
                narration=beat.narration,
                caption=beat.caption,
                visual_prompt=beat.visual_prompt[:500],
                diagram_label=beat.diagram_label,
                duration_seconds=min(30.0, max(3.0, beat.duration_seconds)),
            )
            for beat in self.beats[:6]
        ]
        return Storyboard(
            topic=self.topic,
            title=self.title,
            scenes=scenes,
            hashtags=self.hashtags,
            is_aigc=self.is_aigc,
        )


class LessonCritique(BaseModel):
    score: float = Field(ge=0.0, le=10.0)
    hook_strength: float = Field(ge=0.0, le=10.0)
    clarity_score: float = Field(ge=0.0, le=10.0)
    pacing_score: float = Field(ge=0.0, le=10.0)
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    revision_notes: list[str] = Field(default_factory=list)
    approved: bool


class VisualBrief(BaseModel):
    prompt: str = Field(min_length=20, max_length=1500)
    negative_prompt: str = Field(min_length=3, max_length=500)
    focal_point_y: float = Field(default=0.48, ge=0.2, le=0.75)
    lighting_style: str = Field(min_length=3, max_length=160)
    color_palette: list[str] = Field(min_length=2, max_length=5)


class QualityCheck(BaseModel):
    name: str
    passed: bool
    detail: str


class LessonCreateRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200)
    target_duration_seconds: int = Field(default=30, ge=15, le=90)
    audience_level: str = Field(default="beginner", max_length=60)
    max_revisions: int = Field(default=2, ge=0, le=4)


class LessonImageResponse(BaseModel):
    lesson: LessonPackage
    image_path: str
    width: int
    height: int
    image_provider: str
    scene_images: list[str] = Field(default_factory=list)
    revisions_used: int
    critiques: list[LessonCritique] = Field(default_factory=list)
    quality_checks: list[QualityCheck] = Field(default_factory=list)


class ResearchSource(BaseModel):
    url: str
    title: str
    published: str | None = None
    relevance: float = Field(ge=0.0, le=1.0)


class VerifiedClaim(BaseModel):
    claim: str = Field(min_length=5, max_length=400)
    source_url: str
    evidence: str = Field(min_length=5, max_length=700)
    kind: str = Field(default="capability", max_length=40)


class EvidenceNodeType(str, Enum):
    SOURCE = "source"
    CLAIM = "claim"
    LIMITATION = "limitation"
    STATEMENT = "statement"
    # Code repositories and discussions: kept for provenance, never used to support a statement.
    CONTEXT = "context"


class EvidenceRelation(str, Enum):
    REPORTS = "reports"
    CORROBORATES = "corroborates"
    LIMITS = "limits"
    SUPPORTS = "supports"
    REFUTES = "refutes"
    CONTRADICTS = "contradicts"


class EvidenceNode(BaseModel):
    id: str
    node_type: EvidenceNodeType
    text: str
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceEdge(BaseModel):
    source_id: str
    target_id: str
    relation: EvidenceRelation
    score: float = Field(ge=0.0, le=1.0)
    evidence: str = ""


class EvidenceMetrics(BaseModel):
    sources_retrieved: int = 0
    sources_verified: int = 0
    claims_extracted: int = 0
    limitations_extracted: int = 0
    corroborated_claims: int = 0
    contradicted_claims: int = 0
    independent_sources: int = 0
    cross_source_edges: int = 0
    statements_checked: int = 0
    supported_statements: int = 0
    unsupported_statements: int = 0
    unsupported_rate: float = 0.0
    # 0.0 until statements_checked > 0: nothing verified is not the same as everything verified.
    verification_accuracy: float = 0.0
    evidence_coverage: float = 0.0
    mean_support_score: float = 0.0


class StatementVerification(BaseModel):
    sentence: str
    supported: bool
    best_score: float = Field(ge=0.0, le=1.0)
    matched_source_url: str | None = None
    supporting_node_ids: list[str] = Field(default_factory=list)
    corroborating_sources: int = 0
    reason: str


class EvidenceGraphData(BaseModel):
    nodes: dict[str, EvidenceNode] = Field(default_factory=dict)
    edges: list[EvidenceEdge] = Field(default_factory=list)
    metrics: EvidenceMetrics = Field(default_factory=EvidenceMetrics)


class ResearchBrief(BaseModel):
    topic: str
    title: str = Field(min_length=3, max_length=120)
    summary: str = Field(min_length=10, max_length=700)
    sources: list[ResearchSource] = Field(min_length=1, max_length=5)
    verified_claims: list[VerifiedClaim] = Field(min_length=1, max_length=8)
    limitations: list[str] = Field(default_factory=list, max_length=5)
    audience_relevance: str = Field(min_length=5, max_length=400)
    content_angles: list[str] = Field(min_length=1, max_length=5)
    suggested_hook: str = Field(min_length=5, max_length=120)
    # How well the evidence answers the topic (see evidence_confidence); never the model's own opinion.
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_reasons: list[str] = Field(default_factory=list)
    evidence_graph: EvidenceGraphData | None = None
    evidence_metrics: EvidenceMetrics | None = None


class ResearchRequest(BaseModel):
    task: str = Field(min_length=5, max_length=400)
    max_iterations: int = Field(default=8, ge=2, le=10)


class ResearchResponse(BaseModel):
    brief: ResearchBrief
    stop_reason: str
    iterations: int
    trace: list[dict] = Field(default_factory=list)
    evidence_metrics: EvidenceMetrics | None = None
    # Search log and completion criteria (a DiscoveryReport); None when only single-source tools ran.
    discovery: dict[str, Any] | None = None
    # Which provider actually answered each model call of this run: {"summary": {...}, "calls": [...]}
    # (see app.agent.llm.ProviderLedger). None in responses made before provider recording existed.
    provider_usage: dict[str, Any] | None = None


class ClaimCheck(BaseModel):
    sentence: str
    supported: bool
    matched_source_url: str | None = None
    note: str


class QualityReport(BaseModel):
    approved: bool
    # Passed the offline checks, but no AI fact-check ran: usable for review, never publishable as is.
    draft: bool = False
    fact_check_score: float = Field(ge=0.0, le=10.0)
    originality_score: float = Field(ge=0.0, le=10.0)
    script_score: float = Field(ge=0.0, le=10.0)
    duplicate_of: str | None = None
    claim_checks: list[ClaimCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    revision_notes: list[str] = Field(default_factory=list)
    evidence_metrics: EvidenceMetrics | None = None
    evidence_graph: EvidenceGraphData | None = None


class ProductionResult(BaseModel):
    lesson: LessonPackage
    image_path: str | None = None
    video_path: str | None = None
    scene_images: list[str] = Field(default_factory=list)
    image_provider: str | None = None
    tts_provider: str | None = None
    quality_checks: list[QualityCheck] = Field(default_factory=list)
    publish_status: str = "pending_human_approval"


class TrendSignal(BaseModel):
    keyword: str = Field(min_length=2, max_length=120)
    source: str = Field(min_length=2, max_length=80)
    metric: str = Field(min_length=2, max_length=60)
    value: float
    captured_at: str
    url: str | None = None


class AudienceAssessment(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    content_pillar: ContentPillar
    target_audience: str = Field(min_length=5, max_length=200)
    audience_problem: str = Field(min_length=5, max_length=300)
    emotional_angle: str = Field(min_length=5, max_length=200)
    suggested_hook: str = Field(min_length=5, max_length=140)
    hook_type: HookType
    curiosity_potential: float = Field(ge=0.0, le=10.0)
    audience_relevance: float = Field(ge=0.0, le=10.0)
    emotional_appeal: float = Field(ge=0.0, le=10.0)
    practical_value: float = Field(ge=0.0, le=10.0)
    shareability_potential: float = Field(ge=0.0, le=10.0)
    accessibility: float = Field(ge=0.0, le=10.0)
    trend_relevance: float | None = Field(default=None, ge=0.0, le=10.0)
    evidence_score: float = Field(ge=0.0, le=10.0)
    audience_score: float = Field(ge=0.0, le=10.0)
    confidence: float = Field(ge=0.0, le=1.0)
    score_reasons: dict[str, str] = Field(default_factory=dict)
    risks: list[str] = Field(default_factory=list)
    evidence_gap: bool = False
    recommended_duration_seconds: int = Field(default=30, ge=15, le=90)
    trend_source: str | None = None
    is_virality_prediction: bool = False


class TopicCandidate(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    pillar: ContentPillar
    source_kind: str = Field(min_length=2, max_length=60)
    source_urls: list[str] = Field(default_factory=list)
    evidence_hint: str = Field(default="", max_length=600)
    requires_research: bool = True
    trend_signal: TrendSignal | None = None
    assessment: AudienceAssessment | None = None
    # Keywords research would search for this topic (scholarly terms, not the reel wording); None for a candidate
    # that is itself a paper.
    research_query: str | None = Field(default=None, max_length=200)
    # Cited, non-retracted OpenAlex works matching research_query in title or abstract; None when not checked or
    # the check failed.
    evidence_depth: int | None = None
    # The best-matching of those works: "title (year, cited N)".
    evidence_examples: list[str] = Field(default_factory=list)


class ScoutPick(BaseModel):
    """A reel angle the ContentScout proposes. Sources and figures come from its tools, never from the model."""

    proposal_id: str
    angle: str = Field(min_length=10, max_length=160)
    hook: str = Field(min_length=5, max_length=140)
    reason: str = Field(default="", max_length=400)
    pillar: ContentPillar
    based_on: str = Field(min_length=3, max_length=300)
    source_kind: str
    source_urls: list[str] = Field(default_factory=list)
    trend_signal: TrendSignal | None = None
    research_query: str = Field(default="", max_length=200)
    evidence_depth: int | None = None
    evidence_examples: list[str] = Field(default_factory=list)


class ScoutCandidate(BaseModel):
    """A topic the Scout considered, as its tools found it (for transparency next to the picks)."""

    candidate_id: str
    topic: str
    source_kind: str
    source_urls: list[str] = Field(default_factory=list)
    trend_signal: TrendSignal | None = None
    research_query: str | None = None
    evidence_depth: int | None = None


class ScoutResult(BaseModel):
    """A shortlist for a person to choose from; the Scout never starts a reel by itself."""

    picks: list[ScoutPick] = Field(default_factory=list)
    candidates: list[ScoutCandidate] = Field(default_factory=list)
    status: str = "awaiting_human_choice"
    stop_reason: str | None = None
    iterations: int = 0
    decision_mode: str = "llm"
    candidates_seen: int = 0
    notes: list[str] = Field(default_factory=list)


class VideoPerformance(BaseModel):
    video_id: str = Field(min_length=1, max_length=120)
    run_id: str | None = None
    title: str = Field(default="", max_length=200)
    topic: str = Field(default="", max_length=300)
    published_at: str | None = None
    views: int = Field(ge=0)
    average_watch_time_seconds: float | None = Field(default=None, ge=0.0)
    completion_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    likes: int = Field(default=0, ge=0)
    shares: int = Field(default=0, ge=0)
    saves: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)
    profile_visits: int | None = Field(default=None, ge=0)
    new_followers: int | None = Field(default=None, ge=0)
    traffic_source: dict[str, float] = Field(default_factory=dict)
    duration_seconds: float = Field(gt=0.0, le=600.0)
    content_pillar: ContentPillar
    hook_type: HookType | None = None
    experiment_id: str | None = None
    variant_id: str | None = None

    @property
    def shares_per_1k(self) -> float:
        return round(1000.0 * self.shares / max(1, self.views), 3)

    @property
    def saves_per_1k(self) -> float:
        return round(1000.0 * self.saves / max(1, self.views), 3)

    @property
    def follows_per_1k(self) -> float:
        return round(1000.0 * (self.new_followers or 0) / max(1, self.views), 3)

    @property
    def comments_per_1k(self) -> float:
        return round(1000.0 * self.comments / max(1, self.views), 3)

    @property
    def watch_ratio(self) -> float | None:
        if self.average_watch_time_seconds is None:
            return None
        return round(min(1.5, self.average_watch_time_seconds / self.duration_seconds), 4)


class ExperimentType(str, Enum):
    HOOK_VARIATION = "same_topic_different_hooks"
    STORYTELLING_VARIATION = "same_hook_different_storytelling"
    DURATION_VARIATION = "different_durations"
    PILLAR_VARIATION = "different_pillars"


class ExperimentVariant(BaseModel):
    variant_id: str = Field(min_length=1, max_length=60)
    label: str = Field(min_length=1, max_length=120)
    hook_type: HookType | None = None
    storytelling_style: str | None = Field(default=None, max_length=80)
    duration_seconds: int | None = Field(default=None, ge=15, le=90)
    content_pillar: ContentPillar | None = None
    video_ids: list[str] = Field(default_factory=list)


class ContentExperiment(BaseModel):
    experiment_id: str = Field(min_length=3, max_length=80)
    name: str = Field(min_length=3, max_length=160)
    experiment_type: ExperimentType
    hypothesis: str = Field(min_length=5, max_length=400)
    topic: str | None = Field(default=None, max_length=300)
    variants: list[ExperimentVariant] = Field(min_length=2, max_length=6)
    status: str = Field(default="planned", pattern=r"^(planned|running|completed|inconclusive)$")
    min_views_per_variant: int = Field(default=500, ge=1)
    created_at: str
    winner_variant_id: str | None = None
    conclusion: str | None = None


class PerformanceInsights(BaseModel):
    total_videos: int
    total_views: int
    min_sample_size: int
    sufficient_data: bool
    pillar_ranking: list[dict[str, Any]] = Field(default_factory=list)
    hook_ranking: list[dict[str, Any]] = Field(default_factory=list)
    duration_ranking: list[dict[str, Any]] = Field(default_factory=list)
    top_converting_topics: list[dict[str, Any]] = Field(default_factory=list)
    underperforming_subjects: list[dict[str, Any]] = Field(default_factory=list)
    recommended_pillar_weights: dict[str, float] = Field(default_factory=dict)
    preferred_hooks: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class OrchestrateRequest(BaseModel):
    task: str | None = Field(default=None, min_length=5, max_length=400)
    target_duration_seconds: int | None = Field(default=None, ge=15, le=90)
    max_react_iterations: int = Field(default=8, ge=2, le=10)
    produce_media: bool = True
    illustrate_scenes: bool = True
    pillar: ContentPillar | None = None
    use_feedback: bool = True
    discover_topic: bool = False


class TopicDiscoverRequest(BaseModel):
    pillar: ContentPillar | None = None
    limit: int = Field(default=6, ge=1, le=20)
    include_live: bool = True
    fetch_feeds: bool = False


class AudienceAssessRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    pillar: ContentPillar | None = None
    run_research: bool = False
    max_react_iterations: int = Field(default=8, ge=2, le=10)


class AnalyticsImportRequest(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    link_runs: bool = True


class ExperimentCreateRequest(BaseModel):
    name: str = Field(min_length=3, max_length=160)
    experiment_type: ExperimentType
    hypothesis: str = Field(min_length=5, max_length=400)
    topic: str | None = Field(default=None, max_length=300)
    min_views_per_variant: int = Field(default=500, ge=1)
    variants: list[ExperimentVariant] = Field(min_length=2, max_length=6)


class OrchestrateResponse(BaseModel):
    run_dir: str
    research: ResearchBrief
    script: LessonPackage
    quality: QualityReport
    audience: AudienceAssessment | None = None
    production: ProductionResult | None = None
    script_revisions: int = 0
    react_stop_reason: str
    react_iterations: int
    react_trace: list[dict] = Field(default_factory=list)
    publish_status: str = "pending_human_approval"


_EVALUATION_CONTRACT_EXPORTS = frozenset(
    {
        "EvaluationContext",
        "EvidenceObservation",
        "EvaluationInterpretation",
        "ImprovementHypothesis",
        "EvaluationCriterion",
        "EvaluationProfile",
        "EvaluationRubric",
        "EvaluationFinding",
        "EvaluatedWeakness",
        "EvaluationReport",
        "EvaluationDisagreement",
        "CriticalFailure",
        "EvaluationDecisionState",
        "EvaluationDimension",
        "ImprovementTask",
        "ImprovementPlan",
        "VerificationCriterion",
        "HumanReview",
        "EvaluationBenchmarkItem",
        "EvaluatorReliabilityReport",
        "EvaluatorRunRecord",
        "TrackScores",
    }
)


def __getattr__(name: str):
    if name in _EVALUATION_CONTRACT_EXPORTS:
        from app.agent.creative import contracts

        return getattr(contracts, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
