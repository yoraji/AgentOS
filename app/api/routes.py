from fastapi import APIRouter, Depends, HTTPException, Request

from app.agent.audience_intelligence import AudienceIntelligence
from app.agent.educator_agent import EducatorAgent
from app.agent.performance_intelligence import PerformanceIntelligence
from app.agent.research_agent import ResearchAgent
from app.agent.content_scout import ContentScout
from app.agent.topic_discovery import TopicDiscovery
from app.control_center.container import get_container
from app.control_center.security import ControlCenterError, resolve_import_path
from app.schemas import (
    AnalyticsImportRequest,
    AudienceAssessRequest,
    AudienceAssessment,
    ContentExperiment,
    ExperimentCreateRequest,
    LessonCreateRequest,
    LessonImageResponse,
    LessonPackage,
    OrchestrateRequest,
    OrchestrateResponse,
    PerformanceInsights,
    ResearchRequest,
    ResearchResponse,
    Storyboard,
    TopicCandidate,
    TopicDiscoverRequest,
    VideoCreateRequest,
    VideoCreateResponse,
    ScoutResult,
)
from app.services.character_service import CharacterService
from app.services.lesson_pipeline import LessonPipeline
from app.services.orchestrator import ContentOrchestrator
from app.services.pipeline import VideoPipeline

router = APIRouter(prefix="/api/v1", tags=["agents"])


def _rate_limit(request: Request, bucket: str) -> None:
    container = get_container(request)
    container.rate_limiter.check(f"{request.client.host if request.client else 'local'}:{bucket}")


@router.post("/agents/run", response_model=OrchestrateResponse)
async def run_pipeline(http_request: Request, request: OrchestrateRequest) -> OrchestrateResponse:
    _rate_limit(http_request, "agents_run")
    orchestrator = ContentOrchestrator()
    try:
        return await orchestrator.run(
            task=request.task,
            target_duration_seconds=request.target_duration_seconds,
            max_react_iterations=request.max_react_iterations,
            produce_media=request.produce_media,
            illustrate_scenes=request.illustrate_scenes,
            pillar=request.pillar,
            use_feedback=request.use_feedback,
            discover_topic=request.discover_topic,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline run failed: {exc}") from exc


@router.post("/topics/discover", response_model=list[TopicCandidate], tags=["growth"])
async def discover_topics(request: TopicDiscoverRequest) -> list[TopicCandidate]:
    discovery = TopicDiscovery()
    try:
        return await discovery.discover(
            pillar=request.pillar,
            limit=request.limit,
            include_live=request.include_live,
            fetch_feeds=request.fetch_feeds,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Topic discovery failed: {exc}") from exc


@router.post("/topics/scout", response_model=ScoutResult, tags=["growth"])
async def scout_topics() -> ScoutResult:
    """ContentScout shortlist of reel angles for a person to choose from; it never starts a reel."""
    try:
        return await ContentScout().scout()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Content scout failed: {exc}") from exc


@router.post("/audience/assess", response_model=AudienceAssessment, tags=["growth"])
async def assess_audience(request: AudienceAssessRequest) -> AudienceAssessment:
    brief = None
    if request.run_research:
        brief = (await ResearchAgent().run(request.topic, max_iterations=request.max_react_iterations)).brief
    return await AudienceIntelligence().assess(request.topic, brief=brief, pillar_hint=request.pillar)


@router.post("/analytics/import", tags=["growth"])
async def import_analytics(http_request: Request, request: AnalyticsImportRequest) -> dict[str, int | str]:
    container = get_container(http_request)
    path = resolve_import_path(container.settings, request.path)
    try:
        result = PerformanceIntelligence(container.settings).import_file(path, link_runs=request.link_runs)
        return {"status": "ok", **result}
    except ControlCenterError:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Analytics import failed: {exc}") from exc


@router.get("/performance/insights", response_model=PerformanceInsights, tags=["growth"])
async def performance_insights() -> PerformanceInsights:
    return PerformanceIntelligence().analyze()


@router.post("/experiments", response_model=ContentExperiment, tags=["growth"])
async def create_experiment(request: ExperimentCreateRequest) -> ContentExperiment:
    return PerformanceIntelligence().create_experiment(
        name=request.name,
        experiment_type=request.experiment_type,
        hypothesis=request.hypothesis,
        variants=request.variants,
        topic=request.topic,
        min_views_per_variant=request.min_views_per_variant,
    )


@router.post("/experiments/{experiment_id}/evaluate", response_model=ContentExperiment, tags=["growth"])
async def evaluate_experiment(experiment_id: str) -> ContentExperiment:
    try:
        return PerformanceIntelligence().evaluate_experiment(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/research", response_model=ResearchResponse)
async def run_research(request: ResearchRequest) -> ResearchResponse:
    agent = ResearchAgent()
    try:
        return await agent.run(request.task, max_iterations=request.max_iterations)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Research failed: {exc}") from exc


@router.post("/lessons", response_model=LessonPackage)
async def create_lesson(request: LessonCreateRequest) -> LessonPackage:
    agent = EducatorAgent()
    try:
        result = await agent.generate_lesson(
            topic=request.topic,
            target_duration_seconds=request.target_duration_seconds,
            audience_level=request.audience_level,
            max_revisions=request.max_revisions,
        )
        return result.lesson
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lesson generation failed: {exc}") from exc


@router.post("/lessons/image", response_model=LessonImageResponse)
async def create_lesson_image(request: LessonCreateRequest) -> LessonImageResponse:
    pipeline = LessonPipeline()
    try:
        return await pipeline.generate(
            topic=request.topic,
            target_duration_seconds=request.target_duration_seconds,
            audience_level=request.audience_level,
            max_revisions=request.max_revisions,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lesson image generation failed: {exc}") from exc


@router.post("/lessons/character")
async def refresh_character(http_request: Request, force: bool = False) -> dict[str, str]:
    if force:
        _rate_limit(http_request, "character_force")
    try:
        path = await CharacterService().ensure_character(force=force)
        return {"character_path": str(path.resolve())}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Character generation failed: {exc}") from exc


@router.post("/storyboards", response_model=Storyboard, tags=["videos"])
async def create_storyboard(request: VideoCreateRequest) -> Storyboard:
    agent = EducatorAgent()
    result = await agent.generate_lesson(request.topic, request.target_duration_seconds)
    return result.lesson.to_storyboard()


@router.post("/videos", response_model=VideoCreateResponse, tags=["videos"])
async def create_video(http_request: Request, request: VideoCreateRequest) -> VideoCreateResponse:
    _rate_limit(http_request, "videos")
    pipeline = VideoPipeline()
    try:
        return await pipeline.generate(request.topic, request.target_duration_seconds)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video generation failed: {exc}") from exc
