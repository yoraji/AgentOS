import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.agent.performance_intelligence import PerformanceIntelligence, video_growth_index
from app.control_center.container import ControlCenterContainer, get_container
from app.control_center.contracts import (
    AgentDetail,
    AgentSummary,
    AnalyticsUploadRequest,
    ApprovalDecisionRequest,
    ApprovalStatus,
    ApprovalSummary,
    CancelResponse,
    ErrorEnvelope,
    EvaluationDetail,
    EvaluationSummary,
    OperationalState,
    Page,
    ResearchDetail,
    ResearchSummary,
    RevisionSummary,
    RunCreateRequest,
    RunDetail,
    RunEvent,
    RunStatus,
    RunSummary,
    SystemHealth,
    SystemOverview,
    ToolSummary,
    VideoDetail,
    VideoSummary,
)
from app.control_center.events import sse_event_generator
from app.control_center.scouts import ScoutRunDetail, ScoutRunSummary
from app.control_center.investigations import (
    ChallengeRequest,
    ChallengeResponse,
    InvestigationCreateRequest,
    InvestigationDetail,
    InvestigationSummary,
)
from app.control_center.security import ControlCenterError, resolve_artifact_path
from app.schemas import ContentPillar

router = APIRouter(prefix="/api/v1", tags=["control-center"])
ContainerDep = Annotated[ControlCenterContainer, Depends(get_container)]


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "local"


def _enforce_rate(container: ControlCenterContainer, request: Request, bucket: str) -> None:
    container.rate_limiter.check(f"{_client_key(request)}:{bucket}")


# ── System ────────────────────────────────────────────────────────────────
@router.get("/system/overview", response_model=SystemOverview, summary="Command Center overview")
def system_overview(container: ContainerDep) -> SystemOverview:
    return container.system.overview()


@router.get("/system/health", response_model=SystemHealth, summary="Subsystem health checks")
def system_health(container: ContainerDep) -> SystemHealth:
    return container.system.health()


@router.get("/system/capabilities", response_model=list, summary="Verified implementation status of all modules")
def system_capabilities(container: ContainerDep) -> list:
    return [c.model_dump(mode="json") for c in container.system.capabilities()]


@router.get("/system/providers", response_model=list, summary="Model provider configuration (secrets redacted)")
def system_providers(container: ContainerDep) -> list:
    return container.system.providers()


@router.get("/system/metrics", response_model=dict, summary="API request and process metrics")
def system_metrics(container: ContainerDep) -> dict:
    return {"api": container.system.api_metrics(), "process": container.system.health().process}


@router.get("/system/logs", response_model=Page[dict[str, Any]], summary="Structured logs correlated by run ID")
def system_logs(
    container: ContainerDep,
    run_id: str | None = None,
    level: str | None = None,
    search: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> Page[dict[str, Any]]:
    return container.system.list_logs(run_id=run_id, level=level, search=search, page=page, page_size=page_size)


# ── Agents & Tools ────────────────────────────────────────────────────────
@router.get("/agents", response_model=list[AgentSummary], summary="List agents and supporting subsystems")
def list_agents(container: ContainerDep) -> list[AgentSummary]:
    return container.registry.list_agents()


@router.get("/agents/{agent_id}", response_model=AgentDetail, summary="Agent profile, configuration, and recent executions")
def get_agent(agent_id: str, container: ContainerDep) -> AgentDetail:
    agent = container.registry.get_agent(agent_id)
    if agent is None:
        raise ControlCenterError(404, "not_found", f"Unknown agent '{agent_id}'.")
    return agent


@router.get("/tools", response_model=list[ToolSummary], summary="Tool registry explorer (read-only)")
def list_tools(container: ContainerDep, agent_id: str | None = None) -> list[ToolSummary]:
    return container.registry.list_tools(agent_id=agent_id)


# ── Runs ──────────────────────────────────────────────────────────────────
@router.post("/runs", response_model=RunSummary, status_code=202, summary="Start an asynchronous AgentOS pipeline run")
def create_run(request: Request, body: RunCreateRequest, container: ContainerDep) -> RunSummary:
    _enforce_rate(container, request, "runs")
    if body.pillar is not None:
        try:
            ContentPillar(body.pillar)
        except ValueError as exc:
            raise ControlCenterError(422, "validation_error", f"Unknown content pillar '{body.pillar}'.") from exc
    return container.runs.start_run(body)


@router.get("/runs", response_model=Page[RunSummary], summary="Search, filter, sort, and paginate runs")
def list_runs(
    container: ContainerDep,
    search: str | None = Query(default=None, max_length=200),
    status: RunStatus | None = None,
    execution_type: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    sort_by: str = "created_at",
    sort_order: str = Query(default="desc", pattern="^(asc|desc)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
) -> Page[RunSummary]:
    return container.runs.list_runs(
        search=search,
        status=status,
        execution_type=execution_type,
        date_from=f"{date_from.isoformat()}T00:00:00+00:00" if date_from else None,
        date_to=f"{date_to.isoformat()}T23:59:59+00:00" if date_to else None,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )


@router.get("/runs/{run_id}", response_model=RunDetail, summary="Full run inspection across all pipeline stages")
def get_run(run_id: str, container: ContainerDep) -> RunDetail:
    return container.runs.get_run(run_id)


@router.get("/runs/{run_id}/events", response_model=list[RunEvent], summary="Persisted run events with cursor pagination")
def list_run_events(
    run_id: str,
    container: ContainerDep,
    after_seq: int = Query(default=0, ge=0),
    event_type: str | None = None,
    limit: int = Query(default=500, ge=1, le=2000),
) -> list[RunEvent]:
    if container.db.get_run(run_id) is None:
        raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
    return container.db.list_events(run_id, after_seq=after_seq, event_type=event_type, limit=limit)


@router.get("/runs/{run_id}/stream", summary="Server-Sent Events stream with Last-Event-ID reconnection")
async def stream_run_events(run_id: str, request: Request, container: ContainerDep) -> StreamingResponse:
    if container.db.get_run(run_id) is None:
        raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
    header_cursor = request.headers.get("last-event-id")
    query_cursor = request.query_params.get("after_seq")
    try:
        last_seq = int(header_cursor or query_cursor or 0)
    except ValueError:
        last_seq = 0
    return StreamingResponse(
        sse_event_generator(db=container.db, bus=container.bus, request=request, run_id=run_id, last_event_id=last_seq),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.post("/runs/{run_id}/cancel", response_model=CancelResponse, summary="Request cooperative run cancellation")
def cancel_run(run_id: str, container: ContainerDep) -> CancelResponse:
    return container.runs.cancel_run(run_id)


@router.post("/runs/{run_id}/evaluate", response_model=EvaluationDetail, summary="Run post-render EvaluationEngine on a run video")
async def evaluate_run(
    run_id: str,
    request: Request,
    container: ContainerDep,
    version: int = Query(default=1, ge=1, le=100),
    profile_id: str | None = None,
    require_narration: bool = False,
) -> EvaluationDetail:
    _enforce_rate(container, request, "evaluate")
    return await container.evaluations.evaluate_run(
        run_id, version=version, profile_id=profile_id, require_narration=require_narration
    )


# ── Approvals ─────────────────────────────────────────────────────────────
@router.get("/approvals", response_model=Page[ApprovalSummary], summary="Human approval queue")
def list_approvals(
    container: ContainerDep,
    status: ApprovalStatus | None = None,
    run_id: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
) -> Page[ApprovalSummary]:
    return container.approvals.list_approvals(status=status, run_id=run_id, page=page, page_size=page_size)


@router.get("/approvals/{approval_id}", response_model=ApprovalSummary, summary="Approval detail with evaluation context")
def get_approval(approval_id: str, container: ContainerDep) -> ApprovalSummary:
    return container.approvals.get_approval(approval_id)


@router.post("/approvals/{approval_id}/decision", response_model=ApprovalSummary, summary="Record a confirmed human approval decision")
def decide_approval(approval_id: str, body: ApprovalDecisionRequest, container: ContainerDep) -> ApprovalSummary:
    return container.approvals.decide(approval_id, body)


# ── Creative Studio / Videos ──────────────────────────────────────────────
@router.get("/videos", response_model=Page[VideoSummary], summary="Video library across runs and versions")
def list_videos(
    container: ContainerDep,
    search: str | None = Query(default=None, max_length=200),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
) -> Page[VideoSummary]:
    return container.runs.list_videos(search=search, page=page, page_size=page_size)


@router.get("/videos/{video_id}", response_model=VideoDetail, summary="Video playback metadata, scenes, and evaluations")
def get_video(video_id: str, container: ContainerDep) -> VideoDetail:
    return container.runs.get_video(video_id)


@router.get("/videos/{video_id}/versions", response_model=list[VideoSummary], summary="List all immutable versions of a video")
def get_video_versions(video_id: str, container: ContainerDep) -> list[VideoSummary]:
    return container.runs.get_video(video_id).versions


@router.get("/videos/{video_id}/compare", response_model=dict, summary="Compare two versions side-by-side")
def compare_videos(video_id: str, container: ContainerDep, candidate: str = Query(..., min_length=1)) -> dict:
    return container.runs.compare_videos(video_id, candidate)


# ── Evaluations ───────────────────────────────────────────────────────────
@router.get("/evaluations", response_model=Page[EvaluationSummary], summary="List post-render evaluation reports")
def list_evaluations(
    container: ContainerDep,
    run_id: str | None = None,
    video_id: str | None = None,
    decision_state: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
) -> Page[EvaluationSummary]:
    return container.evaluations.list_evaluations(
        run_id=run_id, video_id=video_id, decision_state=decision_state, page=page, page_size=page_size
    )


@router.get("/evaluations/{report_id}", response_model=EvaluationDetail, summary="Full EvaluationReport with observations and gate")
def get_evaluation(report_id: str, container: ContainerDep) -> EvaluationDetail:
    return container.evaluations.get_evaluation(report_id)


# ── Revisions ─────────────────────────────────────────────────────────────
@router.get("/revisions", response_model=list[RevisionSummary], summary="List immutable creative revisions")
def list_revisions(container: ContainerDep, run_id: str | None = None) -> list[RevisionSummary]:
    return container.runs.list_revisions(run_id=run_id)


@router.post("/runs/{run_id}/revisions", status_code=202, summary="Start a selective revision session")
def start_revision(
    run_id: str,
    request: Request,
    container: ContainerDep,
    max_attempts: int = Query(default=1, ge=1, le=3),
) -> dict:
    _enforce_rate(container, request, "revisions")
    return container.runs.start_revision(run_id, max_attempts=max_attempts)


# ── Research & Evidence ───────────────────────────────────────────────────
@router.get("/research", response_model=Page[ResearchSummary], summary="Research briefs across runs")
def list_research(
    container: ContainerDep,
    search: str | None = Query(default=None, max_length=200),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
) -> Page[ResearchSummary]:
    runs = container.runs.list_runs(search=search, page=page, page_size=page_size)
    items: list[ResearchSummary] = []
    for r in runs.items:
        detail = container.runs.get_run(r.run_id)
        brief = detail.research
        if not brief:
            continue
        em = brief.get("evidence_metrics") or {}
        items.append(
            ResearchSummary(
                run_id=r.run_id,
                topic=brief.get("topic", r.topic),
                title=brief.get("title", r.topic),
                created_at=r.created_at,
                source_count=len(brief.get("sources") or []),
                claim_count=len(brief.get("verified_claims") or []),
                unsupported_statements=em.get("unsupported_statements"),
                confidence=brief.get("confidence"),
                content_pillar=(detail.audience or {}).get("content_pillar"),
            )
        )
    return Page(items=items, total=runs.total, page=runs.page, page_size=runs.page_size)


@router.get("/research/{run_id}", response_model=ResearchDetail, summary="Trace topic → brief → claim → evidence → script beat")
def get_research(run_id: str, container: ContainerDep) -> ResearchDetail:
    detail = container.runs.get_run(run_id)
    if not detail.research:
        raise ControlCenterError(404, "no_research", f"Run '{run_id}' has no research brief.")
    brief = detail.research
    em = brief.get("evidence_metrics") or {}
    return ResearchDetail(
        run_id=run_id,
        topic=brief.get("topic", detail.topic),
        title=brief.get("title", detail.topic),
        created_at=detail.created_at,
        source_count=len(brief.get("sources") or []),
        claim_count=len(brief.get("verified_claims") or []),
        unsupported_statements=em.get("unsupported_statements"),
        confidence=brief.get("confidence"),
        content_pillar=(detail.audience or {}).get("content_pillar"),
        brief=brief,
        audience=detail.audience,
        evidence_graph=detail.evidence_graph,
        script_beats=(detail.script or {}).get("beats") or [],
        claim_checks=(detail.quality_reports[-1].get("claim_checks") if detail.quality_reports else []) or [],
    )


@router.get("/evidence/{run_id}", summary="EvidenceGraph nodes, edges, and statement verdicts for a run")
def get_evidence(run_id: str, container: ContainerDep) -> dict:
    detail = container.runs.get_run(run_id)
    if not detail.evidence_graph:
        raise ControlCenterError(404, "no_evidence", f"Run '{run_id}' has no EvidenceGraph.")
    return {
        "run_id": run_id,
        "evidence_graph": detail.evidence_graph,
        "claim_checks": (detail.quality_reports[-1].get("claim_checks") if detail.quality_reports else []) or [],
    }


# ── Content Scout ────────────────────────────────────────────────────────
@router.post("/scouts", response_model=ScoutRunSummary, status_code=202,
             summary="Start a Content Scout run (one at a time); it proposes reel angles and never starts a reel")
def start_scout(request: Request, container: ContainerDep) -> ScoutRunSummary:
    _enforce_rate(container, request, "runs")
    return container.scouts.start()


@router.get("/scouts", response_model=Page[ScoutRunSummary], summary="Content Scout history")
def list_scouts(
    container: ContainerDep, page: int = Query(default=1, ge=1), page_size: int = Query(default=25, ge=1, le=200),
) -> Page[ScoutRunSummary]:
    return container.scouts.list_scouts(page=page, page_size=page_size)


@router.get("/scouts/{run_id}", response_model=ScoutRunDetail, summary="A scout run with its picks and candidates")
def get_scout(run_id: str, container: ContainerDep) -> ScoutRunDetail:
    return container.scouts.detail(run_id)


@router.post("/scouts/{run_id}/cancel", response_model=ScoutRunSummary, summary="Request cooperative cancellation")
def cancel_scout(run_id: str, container: ContainerDep) -> ScoutRunSummary:
    return container.scouts.cancel(run_id)


# ── Research Studio: investigations ──────────────────────────────────────
@router.post("/investigations", response_model=InvestigationSummary, status_code=202, summary="Start a research-only investigation")
def start_investigation(body: InvestigationCreateRequest, request: Request, container: ContainerDep) -> InvestigationSummary:
    _enforce_rate(container, request, "runs")
    return container.investigations.start(body)


@router.get("/investigations", response_model=Page[InvestigationSummary], summary="Investigation history")
def list_investigations(
    container: ContainerDep,
    search: str | None = Query(default=None, max_length=200),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
) -> Page[InvestigationSummary]:
    return container.investigations.list_investigations(search=search, page=page, page_size=page_size)


@router.get("/investigations/compare", summary="Compare the research quality of two investigations")
def compare_investigations(
    container: ContainerDep, a: str = Query(min_length=1, max_length=200), b: str = Query(min_length=1, max_length=200)
) -> dict:
    return container.investigations.compare(a, b)


@router.get("/investigations/{run_id}", response_model=InvestigationDetail, summary="Questions, sources, claims, relations and trace")
def get_investigation(run_id: str, container: ContainerDep) -> InvestigationDetail:
    return container.investigations.detail(run_id)


@router.post("/investigations/{run_id}/cancel", response_model=InvestigationSummary, summary="Request cooperative cancellation")
def cancel_investigation(run_id: str, container: ContainerDep) -> InvestigationSummary:
    return container.investigations.cancel(run_id)


@router.post("/investigations/{run_id}/resume", response_model=InvestigationSummary, status_code=202,
             summary="Resume an investigation that a provider outage stopped (as a linked follow-up)")
def resume_investigation(run_id: str, container: ContainerDep) -> InvestigationSummary:
    return container.investigations.resume(run_id)


@router.get("/investigations/{run_id}/report", summary="Structured final research report")
def investigation_report(run_id: str, container: ContainerDep) -> dict:
    return container.investigations.report(run_id)


@router.get("/investigations/{run_id}/metrics", summary="Research-quality and execution metrics (unmeasured = not_evaluated)")
def investigation_metrics(run_id: str, container: ContainerDep) -> dict:
    return container.investigations.metrics(run_id)


@router.get("/investigations/{run_id}/export", summary="Export the research as JSON or Markdown")
def export_investigation(
    run_id: str, container: ContainerDep, format: str = Query(default="json", pattern="^(json|markdown)$")
) -> Response:
    if format == "markdown":
        body = container.investigations.export_markdown(run_id)
        return Response(body, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'})
    data = {"report": container.investigations.report(run_id),
            "investigation": container.investigations.detail(run_id).model_dump(mode="json")}
    return Response(json.dumps(data, indent=2, ensure_ascii=False), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'})


@router.post("/investigations/{run_id}/challenge", response_model=ChallengeResponse, summary="Question the research: answer from the record or start a linked follow-up")
def challenge_investigation(run_id: str, body: ChallengeRequest, request: Request, container: ContainerDep) -> ChallengeResponse:
    _enforce_rate(container, request, "runs")
    return container.investigations.challenge(run_id, body)


# ── Unavailable subsystems (explicit, never mocked) ──────────────────────
@router.get("/memory", summary="Creative Memory availability status")
def creative_memory_status(container: ContainerDep) -> dict:
    cap = next(c for c in container.system.capabilities() if c.capability_id == "creative_memory")
    return {"availability": OperationalState.UNAVAILABLE.value, **cap.model_dump(mode="json"), "lessons": [], "observations": []}


@router.get("/auditor", summary="Independent AI Auditor availability status")
def auditor_status(container: ContainerDep) -> dict:
    cap = next(c for c in container.system.capabilities() if c.capability_id == "independent_auditor")
    return {"availability": OperationalState.UNAVAILABLE.value, **cap.model_dump(mode="json"), "reports": [], "disagreements": []}


# ── Audience & Performance Intelligence ───────────────────────────────────
@router.get("/performance/videos", summary="Imported real TikTok performance records with growth index")
def performance_videos(container: ContainerDep) -> dict:
    pi = PerformanceIntelligence(container.settings)
    try:
        videos = pi.load_videos()
    except ValueError as exc:
        raise ControlCenterError(500, "corrupt_store", str(exc)) from exc
    items = [{**v.model_dump(mode="json"), "growth_index": video_growth_index(v)} for v in videos]
    return {
        "availability": "operational",
        "integration": "manual_csv_json_import_only",
        "total": len(items),
        "min_sample_size": 5,
        "sufficient_data": len(items) >= 5,
        "items": items,
    }


@router.get("/performance/experiments", summary="Controlled content experiments")
def performance_experiments(container: ContainerDep) -> dict:
    pi = PerformanceIntelligence(container.settings)
    try:
        experiments = pi.load_experiments()
    except ValueError as exc:
        raise ControlCenterError(500, "corrupt_store", str(exc)) from exc
    return {"total": len(experiments), "items": [e.model_dump(mode="json") for e in experiments]}


@router.post("/analytics/upload", summary="Upload a bounded TikTok Studio CSV/JSON export")
def upload_analytics(body: AnalyticsUploadRequest, container: ContainerDep) -> dict:
    suffix = Path(body.filename).suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise ControlCenterError(400, "invalid_extension", "Only .csv and .json analytics exports are supported.")
    raw_bytes = body.content.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    safe_name = f"upload_{digest}{suffix}"
    upload_dir = container.settings.output_dir / "imports"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / safe_name
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise ControlCenterError(413, "payload_too_large", "Analytics upload exceeds the 10 MB limit.")
    dest.write_bytes(raw_bytes)
    try:
        result = PerformanceIntelligence(container.settings).import_file(dest, link_runs=body.link_runs)
        return {"status": "ok", **result}
    except Exception as exc:
        raise ControlCenterError(400, "import_failed", f"Analytics import failed: {exc}") from exc


# ── Secure Artifact Access ────────────────────────────────────────────────
@router.get("/artifacts/{artifact_path:path}", summary="Stream an allowlisted artifact confined to output/")
def get_artifact(artifact_path: str, container: ContainerDep) -> FileResponse:
    resolved = resolve_artifact_path(container.settings.output_dir, artifact_path)
    media_types = {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".wav": "audio/wav",
        ".json": "application/json",
    }
    return FileResponse(
        path=str(resolved),
        media_type=media_types.get(resolved.suffix.lower(), "application/octet-stream"),
        filename=resolved.name if resolved.suffix.lower() in {".mp4", ".wav", ".png", ".json"} else None,
        content_disposition_type="inline",
    )
