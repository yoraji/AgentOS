from enum import Enum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunStatus(str, Enum):
    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    BLOCKED = "blocked"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_RUN_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.BLOCKED})

PERMITTED_RUN_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.CREATED: frozenset({RunStatus.QUEUED, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.QUEUED: frozenset({RunStatus.RUNNING, RunStatus.CANCELLING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.RUNNING: frozenset(
        {
            RunStatus.WAITING_FOR_APPROVAL,
            RunStatus.BLOCKED,
            RunStatus.COMPLETED,
            RunStatus.FAILED,
            RunStatus.CANCELLING,
        }
    ),
    RunStatus.CANCELLING: frozenset({RunStatus.CANCELLED, RunStatus.FAILED, RunStatus.COMPLETED, RunStatus.WAITING_FOR_APPROVAL, RunStatus.BLOCKED}),
    RunStatus.WAITING_FOR_APPROVAL: frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}),
    RunStatus.BLOCKED: frozenset(),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.CANCELLED: frozenset(),
}


class OperationalState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING = "waiting"
    BLOCKED = "blocked"
    HUMAN_REVIEW_REQUIRED = "human_review_required"
    DISABLED = "disabled"
    UNAVAILABLE = "unavailable"


class ImplementationStatus(str, Enum):
    OPERATIONAL = "operational"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class Severity(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class EventProvenance(str, Enum):
    LIVE = "live"
    HISTORICAL_ARTIFACT = "historical_artifact"


class ErrorDetail(StrictModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorEnvelope(StrictModel):
    error: ErrorDetail


class Page(StrictModel, Generic[T]):
    items: list[T]
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1, le=200)


class AgentSummary(StrictModel):
    agent_id: str
    name: str
    purpose: str
    responsibilities: list[str]
    implementation_status: ImplementationStatus
    operational_state: OperationalState
    model_provider: str | None = None
    model_identifier: str | None = None
    tool_count: int = 0
    dependencies: list[str] = Field(default_factory=list)
    active_runs: int = 0
    total_executions: int = 0
    failed_executions: int = 0
    last_execution_at: str | None = None
    notes: list[str] = Field(default_factory=list)


class AgentDetail(AgentSummary):
    configuration: dict[str, Any] = Field(default_factory=dict)
    recent_executions: list[dict[str, Any]] = Field(default_factory=list)
    recent_errors: list[dict[str, Any]] = Field(default_factory=list)


class ToolSummary(StrictModel):
    name: str
    description: str
    owner_agent: str
    parameters: dict[str, Any]
    timeout_seconds: float
    available: bool = True
    permissions: list[str] = Field(default_factory=list)
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    last_executed_at: str | None = None


class RunCreateRequest(StrictModel):
    task: str | None = Field(default=None, min_length=5, max_length=400)
    target_duration_seconds: int | None = Field(default=None, ge=15, le=90)
    max_react_iterations: int = Field(default=8, ge=2, le=10)
    produce_media: bool = True
    illustrate_scenes: bool = True
    pillar: str | None = None
    use_feedback: bool = True
    discover_topic: bool = False
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    auto_evaluate: bool = True


class RunSummary(StrictModel):
    run_id: str
    topic: str
    execution_type: str
    status: RunStatus
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    duration_ms: float | None = None
    current_stage: str | None = None
    cancel_requested: bool = False
    error: str | None = None
    has_video: bool = False
    video_id: str | None = None
    publish_status: str | None = None
    quality_approved: bool | None = None
    approval_status: str | None = None
    pending_approval_id: str | None = None


class RunLifecycleInfo(StrictModel):
    current: RunStatus
    permitted_transitions: list[RunStatus]
    cancel_requested: bool
    cancellation_mode: str = "cooperative_between_stages_and_react_iterations"


class RunDetail(RunSummary):
    lifecycle: RunLifecycleInfo
    agents_involved: list[str] = Field(default_factory=list)
    run_dir: str | None = None
    research: dict[str, Any] | None = None
    audience: dict[str, Any] | None = None
    script: dict[str, Any] | None = None
    script_versions: list[dict[str, Any]] = Field(default_factory=list)
    quality_reports: list[dict[str, Any]] = Field(default_factory=list)
    production: dict[str, Any] | None = None
    evidence_graph: dict[str, Any] | None = None
    evaluations: list[dict[str, Any]] = Field(default_factory=list)
    revisions: list[dict[str, Any]] = Field(default_factory=list)
    approvals: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    statistics: dict[str, Any] = Field(default_factory=dict)


class RunEvent(StrictModel):
    seq: int
    event_id: str
    run_id: str
    agent_id: str | None = None
    event_type: str
    timestamp: str
    status: str
    severity: Severity = Severity.INFO
    correlation_id: str | None = None
    provenance: EventProvenance = EventProvenance.LIVE
    data: dict[str, Any] = Field(default_factory=dict)


class CancelResponse(StrictModel):
    run_id: str
    status: RunStatus
    cancel_requested: bool
    message: str


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVISION_REQUESTED = "revision_requested"


class ApprovalDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    REQUEST_REVISION = "request_revision"


class ApprovalSummary(StrictModel):
    approval_id: str
    run_id: str
    video_id: str | None = None
    version: int = 1
    status: ApprovalStatus
    reason: str
    proposed_action: str
    requested_at: str
    decided_at: str | None = None
    actor_id: str | None = None
    decision: ApprovalDecision | None = None
    explanation: str | None = None
    topic: str | None = None
    has_video: bool = False
    decision_state: str | None = None
    creative_score: float | None = None
    factual_score: float | None = None
    technical_score: float | None = None
    critical_failures: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ApprovalDecisionRequest(StrictModel):
    decision: ApprovalDecision
    explanation: str = Field(default="", max_length=2000)
    actor_id: str = Field(default="owner", min_length=1, max_length=80)
    confirm: bool = False


class VideoSummary(StrictModel):
    video_id: str
    run_id: str
    version: int = 1
    title: str
    topic: str
    video_path: str
    stream_url: str
    poster_url: str | None = None
    thumbnail_url: str | None = None
    duration_seconds: float | None = None
    created_at: str
    production_status: str
    evaluation_status: str
    approval_status: str
    image_provider: str | None = None
    tts_provider: str | None = None


class SceneInfo(StrictModel):
    scene_index: int
    beat_type: str | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    duration_seconds: float | None = None
    narration: str = ""
    caption: str = ""
    visual_prompt: str = ""
    diagram_label: str | None = None
    image_url: str | None = None
    motion_profile: str | None = None
    transition: str | None = None
    reused_image: bool = False
    reused_audio: bool = False
    weaknesses: list[dict[str, Any]] = Field(default_factory=list)


class VideoDetail(VideoSummary):
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    script: dict[str, Any] | None = None
    transcript: dict[str, Any] | None = None
    scenes: list[SceneInfo] = Field(default_factory=list)
    evaluations: list[dict[str, Any]] = Field(default_factory=list)
    versions: list[VideoSummary] = Field(default_factory=list)
    assets_manifest: dict[str, Any] | None = None


class EvaluationSummary(StrictModel):
    report_id: str
    run_id: str | None = None
    video_id: str
    version: int
    created_at: str
    decision_state: str
    publish_status: str
    creative_score: float | None = None
    factual_score: float | None = None
    technical_score: float | None = None
    evaluated_dimensions: int = 0
    total_dimensions: int = 12
    critical_failures: int = 0
    evaluator_model: str | None = None


class EvaluationDetail(EvaluationSummary):
    report: dict[str, Any]
    gate: dict[str, Any] | None = None
    video_stream_url: str | None = None


class RevisionSummary(StrictModel):
    revision_id: str
    run_id: str
    base_version: int
    target_version: int
    created_at: str
    reason: str
    status: str
    accepted: bool | None = None
    requires_human_review: bool = False
    regenerated_scenes: list[int] = Field(default_factory=list)
    reused_scene_images: list[int] = Field(default_factory=list)
    reused_audio_scenes: list[int] = Field(default_factory=list)
    plan: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)


class ResearchSummary(StrictModel):
    run_id: str
    topic: str
    title: str
    created_at: str
    source_count: int
    claim_count: int
    unsupported_statements: int | None = None
    confidence: float | None = None
    content_pillar: str | None = None


class ResearchDetail(ResearchSummary):
    brief: dict[str, Any]
    audience: dict[str, Any] | None = None
    evidence_graph: dict[str, Any] | None = None
    script_beats: list[dict[str, Any]] = Field(default_factory=list)
    claim_checks: list[dict[str, Any]] = Field(default_factory=list)


class CapabilityStatus(StrictModel):
    capability_id: str
    name: str
    status: ImplementationStatus
    summary: str
    missing_components: list[str] = Field(default_factory=list)
    verified_notes: list[str] = Field(default_factory=list)


class SystemHealth(StrictModel):
    api_status: str
    database_status: str
    storage_status: str
    storage_free_bytes: int | None = None
    storage_total_bytes: int | None = None
    ffmpeg_available: bool
    fonts_available: bool
    background_tasks_active: int
    provider_keys_configured: dict[str, bool]
    recent_error_count: int
    process: dict[str, Any] = Field(default_factory=dict)
    gpu_status: str = "unavailable"


class SystemOverview(StrictModel):
    health: SystemHealth
    agents: list[AgentSummary]
    run_stats: dict[str, Any]
    recent_activity: list[RunEvent]
    priorities: dict[str, Any]
    capabilities: list[CapabilityStatus]


class AnalyticsUploadRequest(StrictModel):
    filename: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=10_000_000)
    link_runs: bool = True
