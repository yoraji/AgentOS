import asyncio
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.creative.revision_controller import RevisionController
from app.config import Settings, get_settings
from app.control_center.contracts import (
    PERMITTED_RUN_TRANSITIONS,
    TERMINAL_RUN_STATUSES,
    ApprovalStatus,
    CancelResponse,
    Page,
    RevisionSummary,
    RunCreateRequest,
    RunDetail,
    RunLifecycleInfo,
    RunStatus,
    RunSummary,
    SceneInfo,
    VideoDetail,
    VideoSummary,
)
from app.control_center.database import ControlCenterDB
from app.control_center.evaluation_service import EvaluationService
from app.control_center.events import EventBus
from app.control_center.indexer import ArtifactIndexer, video_id_for
from app.control_center.security import ControlCenterError, redact_sensitive

AGENT_NAME_TO_ID = {
    "ResearchAgent": "research_agent",
    "ScriptAgent": "script_agent",
    "QualityAgent": "quality_agent",
    "ProductionAgent": "production_agent",
    "AudienceIntelligence": "audience_intelligence",
    "TopicDiscovery": "topic_discovery",
    "creative_revision_controller": "revision_controller",
}

STAGE_TO_AGENT = {
    "research": "research_agent",
    "audience_intelligence": "audience_intelligence",
    "scriptwriting": "script_agent",
    "quality_gate": "quality_agent",
    "production": "production_agent",
    "evaluation": "evaluation_engine",
    "revision": "revision_controller",
}


class RunService:
    def __init__(
        self,
        db: ControlCenterDB,
        bus: EventBus,
        indexer: ArtifactIndexer,
        evaluation_service: EvaluationService,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.bus = bus
        self.indexer = indexer
        self.evaluations = evaluation_service
        self.settings = settings or get_settings()
        self._workers: dict[str, threading.Thread] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._lock = threading.RLock()

    # ── Lifecycle ─────────────────────────────────────────────────────────
    def allocate_run_id(self, task: str | None) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", (task or "discover").lower()).strip("-")[:34] or "research"
        base = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-pipeline-{slug}"
        candidate = base
        counter = 1
        while self.db.get_run(candidate) is not None or (self.settings.output_dir / candidate).exists():
            candidate = f"{base}-{counter}"
            counter += 1
        return candidate

    def start_run(self, request: RunCreateRequest) -> RunSummary:
        if not request.task and not request.discover_topic:
            raise ControlCenterError(422, "validation_error", "Provide a topic task (5-400 chars) or set discover_topic=true.")
        run_id = self.allocate_run_id(request.task)
        topic = request.task or "Autonomous topic discovery"
        run_dir = self.settings.output_dir / run_id
        self.db.create_run(run_id, topic, "pipeline", str(run_dir.resolve()), status=RunStatus.CREATED)
        self.db.transition_run(run_id, RunStatus.QUEUED)
        self.bus.publish_sync(
            run_id=run_id,
            event_type="run.created",
            status="queued",
            data={
                "topic": topic,
                "execution_type": "pipeline",
                "produce_media": request.produce_media,
                "illustrate_scenes": request.illustrate_scenes,
                "discover_topic": request.discover_topic,
                "target_duration_seconds": request.target_duration_seconds,
                "max_react_iterations": request.max_react_iterations,
                "auto_evaluate": request.auto_evaluate,
            },
        )
        cancel_event = threading.Event()
        thread = threading.Thread(
            target=self._worker_entry,
            args=(run_id, request, cancel_event),
            name=f"agentos-run-{run_id[:20]}",
            daemon=True,
        )
        with self._lock:
            self._cancel_flags[run_id] = cancel_event
            self._workers[run_id] = thread
        thread.start()
        return self._summary(self.db.get_run(run_id))

    def cancel_run(self, run_id: str) -> CancelResponse:
        row = self.db.request_cancel(run_id)
        with self._lock:
            flag = self._cancel_flags.get(run_id)
            if flag is not None:
                flag.set()
        status = RunStatus(row["status"])
        if status == RunStatus.QUEUED and run_id not in self._workers:
            row = self.db.transition_run(run_id, RunStatus.CANCELLED, error="cancelled_before_start")
            status = RunStatus.CANCELLED
        self.bus.publish_sync(
            run_id=run_id,
            event_type="run.cancel_requested" if status == RunStatus.CANCELLING else "run.cancelled",
            status=status.value,
            severity="warning",
            data={"cancel_requested": True, "mode": "cooperative"},
        )
        return CancelResponse(
            run_id=run_id,
            status=status,
            cancel_requested=True,
            message=(
                "Cancellation requested; waiting for the active stage or ReAct step to stop cooperatively."
                if status == RunStatus.CANCELLING
                else f"Run is {status.value}."
            ),
        )

    def active_worker_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._workers.values() if t.is_alive())

    def _worker_entry(self, run_id: str, request: RunCreateRequest, cancel_event: threading.Event) -> None:
        from app.agent.react.engine import ExecutionCancelledError
        from app.services.orchestrator import ContentOrchestrator

        try:
            self.db.transition_run(run_id, RunStatus.RUNNING, stage="initializing")
            self.bus.publish_sync(run_id=run_id, event_type="run.started", status="running", data={"run_id": run_id})

            def is_cancelled() -> bool:
                return cancel_event.is_set() or self.db.is_cancel_requested(run_id)

            def on_event(event_type: str, data: dict[str, Any]) -> None:
                agent_name = data.get("agent_name")
                agent_id = AGENT_NAME_TO_ID.get(str(agent_name)) if agent_name else None
                if event_type == "run.stage_started":
                    stage = str(data.get("stage", ""))
                    agent_id = agent_id or STAGE_TO_AGENT.get(stage)
                    self.db.update_run_fields(run_id, current_stage=stage)
                severity = "info"
                if event_type in ("agent.failed", "tool.execution_failed", "run.failed"):
                    severity = "error"
                elif data.get("approved") is False or data.get("evidence_gap") is True:
                    severity = "warning"
                status = "completed" if event_type.endswith("completed") else ("failed" if severity == "error" else "running")
                if event_type == "agent.decision_recorded" and data.get("status") == "final":
                    status = "final"
                self.bus.publish_sync(
                    run_id=run_id,
                    event_type=event_type,
                    agent_id=agent_id,
                    status=status,
                    severity=severity,
                    data=redact_sensitive(data),
                )

            orchestrator = ContentOrchestrator(self.settings)
            result = asyncio.run(
                orchestrator.run(
                    task=request.task,
                    target_duration_seconds=request.target_duration_seconds,
                    max_react_iterations=request.max_react_iterations,
                    produce_media=request.produce_media,
                    illustrate_scenes=request.illustrate_scenes,
                    seed=request.seed,
                    pillar=request.pillar,
                    use_feedback=request.use_feedback,
                    discover_topic=request.discover_topic,
                    run_id=run_id,
                    on_event=on_event,
                    cancel_check=is_cancelled,
                )
            )

            if is_cancelled():
                self.db.transition_run(run_id, RunStatus.CANCELLED, error="cancelled_by_user")
                self.bus.publish_sync(run_id=run_id, event_type="run.cancelled", status="cancelled", severity="warning")
                return

            has_video = bool(result.production and result.production.video_path)
            video_path = Path(result.production.video_path) if has_video else None
            if request.auto_evaluate and has_video and video_path is not None:
                try:
                    self.db.update_run_fields(run_id, current_stage="evaluation")
                    asyncio.run(self.evaluations.evaluate_run(run_id, video_path=video_path, version=1))
                except Exception as exc:
                    self.db.append_log(level="ERROR", logger="control_center.evaluation", message=str(exc), run_id=run_id)

            self.db.update_run_fields(
                run_id,
                topic=result.research.topic,
                has_video=has_video,
                video_id=video_id_for(run_id, 1) if has_video else None,
                publish_status=result.publish_status,
                quality_approved=result.quality.approved,
            )
            evals, _ = self.db.list_evaluations(run_id=run_id, page=1, page_size=1)
            eval_blocked = bool(evals and evals[0]["publish_status"] == "blocked_by_quality_gate")

            if result.publish_status == "blocked_by_quality_gate" or eval_blocked:
                final_status = RunStatus.BLOCKED
                self.db.transition_run(run_id, final_status, publish_status="blocked_by_quality_gate")
            elif has_video and result.publish_status == "pending_human_approval":
                final_status = RunStatus.WAITING_FOR_APPROVAL
                self.db.transition_run(run_id, final_status)
                approval_id = f"apr_{run_id}_v1"
                if not self.db.get_approval(approval_id):
                    reason = "Rendered video passed pre-production checks and awaits mandatory human review before manual TikTok publishing."
                    if evals and evals[0]["decision_state"] != "evaluation_passed":
                        reason = f"Post-render evaluation decision is '{evals[0]['decision_state']}'; human review required."
                    self.db.create_approval(
                        approval_id=approval_id,
                        run_id=run_id,
                        video_id=video_id_for(run_id, 1),
                        version=1,
                        reason=reason,
                        proposed_action="review_video_for_manual_tiktok_publish",
                    )
                    self.bus.publish_sync(
                        run_id=run_id,
                        event_type="approval.requested",
                        status="pending",
                        data={"approval_id": approval_id, "version": 1, "reason": reason},
                    )
            else:
                final_status = RunStatus.COMPLETED
                self.db.transition_run(run_id, final_status)

            self.bus.publish_sync(
                run_id=run_id,
                event_type="run.completed",
                status=final_status.value,
                data={
                    "final_status": final_status.value,
                    "publish_status": "blocked_by_quality_gate" if final_status == RunStatus.BLOCKED else result.publish_status,
                    "quality_approved": result.quality.approved,
                    "has_video": has_video,
                    "react_iterations": result.react_iterations,
                    "script_revisions": result.script_revisions,
                },
            )
        except ExecutionCancelledError as exc:
            self.db.transition_run(run_id, RunStatus.CANCELLED, error=str(exc))
            self.bus.publish_sync(
                run_id=run_id,
                event_type="run.cancelled",
                status="cancelled",
                severity="warning",
                data={"reason": str(exc)},
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.db.transition_run(run_id, RunStatus.FAILED, error=message)
            self.db.append_log(level="ERROR", logger="control_center.run", message=message, run_id=run_id)
            self.bus.publish_sync(
                run_id=run_id,
                event_type="run.failed",
                status="failed",
                severity="error",
                data={"error": message},
            )
        finally:
            with self._lock:
                self._workers.pop(run_id, None)
                self._cancel_flags.pop(run_id, None)

    # ── Queries ───────────────────────────────────────────────────────────
    def list_runs(
        self,
        *,
        search: str | None = None,
        status: RunStatus | None = None,
        execution_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        page: int = 1,
        page_size: int = 25,
    ) -> Page[RunSummary]:
        rows, total = self.db.list_runs(
            search=search,
            status=status,
            execution_type=execution_type,
            date_from=date_from,
            date_to=date_to,
            sort_by=sort_by,
            sort_order=sort_order,
            page=page,
            page_size=page_size,
        )
        return Page(
            items=[self._summary(r) for r in rows],
            total=total,
            page=max(1, page),
            page_size=max(1, min(200, page_size)),
        )

    def get_run(self, run_id: str) -> RunDetail:
        row = self.db.get_run(run_id)
        if row is None:
            raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
        summary = self._summary(row)
        run_dir = Path(row["run_dir"]) if row["run_dir"] else None
        research = self._load_json(run_dir / "research_brief.json") if run_dir else None
        audience = self._load_json(run_dir / "audience_assessment.json") if run_dir else None
        script = self._load_json(run_dir / "lesson.json") or (self._load_json(run_dir / "script.json") if run_dir else None)
        if script is None and run_dir:
            script = self._load_json(run_dir / "storyboard.json") or self._load_json(run_dir / "story.json")
        production = self._load_json(run_dir / "production_result.json") if run_dir else None
        orch = self._load_json(run_dir / "orchestrator_result.json") if run_dir else None
        if research is None and orch:
            research = orch.get("research")
        if script is None and orch:
            script = orch.get("script")
        if production is None and orch:
            production = orch.get("production")
        evidence = self._load_json(run_dir / "evidence_graph.json") if run_dir else None
        if evidence is None and research:
            evidence = research.get("evidence_graph")

        quality_reports: list[dict[str, Any]] = []
        if run_dir:
            for p in sorted(run_dir.glob("quality_report_*.json")):
                data = self._load_json(p)
                if data:
                    quality_reports.append({"file": p.name, **data})
            legacy_q = self._load_json(run_dir / "quality_report.json")
            if legacy_q:
                quality_reports.append({"file": "quality_report.json", **legacy_q})
        if not quality_reports and orch and orch.get("quality"):
            quality_reports.append({"file": "orchestrator_result.json", **orch["quality"]})

        evals, _ = self.db.list_evaluations(run_id=run_id, page=1, page_size=50)
        evaluations = []
        for e in evals:
            full = self.evaluations.get_evaluation(e["report_id"])
            evaluations.append({"summary": e, "gate": full.gate, "track_scores": full.report.get("track_scores"), "critical_failures": full.report.get("critical_failures", [])})

        revisions = self._revisions_for_run(run_id, run_dir)
        approvals, _ = self.db.list_approvals(run_id=run_id, page=1, page_size=50)
        events = self.db.list_events(run_id, limit=1000)
        errors = [
            {"seq": e.seq, "timestamp": e.timestamp, "event_type": e.event_type, "agent_id": e.agent_id, "data": e.data}
            for e in events
            if e.severity in ("error", "critical")
        ]
        if row["error"] and not errors:
            errors.append({"timestamp": row["completed_at"], "event_type": "run.error", "data": {"error": row["error"]}})

        warnings: list[str] = []
        for qr in quality_reports:
            warnings.extend(qr.get("revision_notes") or [])
            warnings.extend(qr.get("issues") or [])

        artifacts = self._list_artifacts(run_dir) if run_dir else []
        agents_involved = sorted({e.agent_id for e in events if e.agent_id} | {"research_agent", "script_agent", "quality_agent"})

        return RunDetail(
            **summary.model_dump(),
            lifecycle=RunLifecycleInfo(
                current=summary.status,
                permitted_transitions=sorted(PERMITTED_RUN_TRANSITIONS[summary.status], key=lambda s: s.value),
                cancel_requested=summary.cancel_requested,
            ),
            agents_involved=agents_involved,
            run_dir=row["run_dir"],
            research=research,
            audience=audience,
            script=script,
            script_versions=[{"attempt": i, "quality": q} for i, q in enumerate(quality_reports)],
            quality_reports=quality_reports,
            production=production,
            evidence_graph=evidence,
            evaluations=evaluations,
            revisions=[r.model_dump(mode="json") for r in revisions],
            approvals=approvals,
            errors=errors,
            warnings=list(dict.fromkeys(warnings)),
            artifacts=artifacts,
            statistics={
                "event_count": len(events),
                "react_steps": sum(1 for e in events if e.event_type.startswith("tool.execution")),
                "tool_failures": sum(1 for e in events if e.event_type == "tool.execution_failed"),
                "artifacts_count": len(artifacts),
            },
        )

    # ── Videos ────────────────────────────────────────────────────────────
    def list_videos(self, *, search: str | None = None, page: int = 1, page_size: int = 25) -> Page[VideoSummary]:
        runs, total = self.db.list_runs(search=search, page=1, page_size=200)
        videos: list[VideoSummary] = []
        for run in runs:
            if not run["has_video"] or not run["run_dir"]:
                continue
            base_video = self._video_summary_for_version(run, 1)
            if base_video:
                videos.append(base_video)
            run_dir = Path(run["run_dir"])
            vroot = run_dir / "versions"
            if vroot.exists():
                for vdir in sorted(vroot.glob("v*")):
                    if vdir.is_dir() and vdir.name[1:].isdigit():
                        v = self._video_summary_for_version(run, int(vdir.name[1:]))
                        if v:
                            videos.append(v)
        videos.sort(key=lambda v: v.created_at, reverse=True)
        page = max(1, page)
        page_size = max(1, min(200, page_size))
        start = (page - 1) * page_size
        return Page(items=videos[start:start + page_size], total=len(videos), page=page, page_size=page_size)

    def get_video(self, video_id: str) -> VideoDetail:
        run_id, version = self._parse_video_id(video_id)
        run = self.db.get_run(run_id)
        if run is None:
            raise ControlCenterError(404, "not_found", f"Unknown video '{video_id}'.")
        base = self._video_summary_for_version(run, version)
        if base is None:
            raise ControlCenterError(404, "no_video", f"Video '{video_id}' has no rendered MP4.")
        vdir = self._version_dir(Path(run["run_dir"]), version)
        project_dir = Path(run["run_dir"])
        script = self._load_json(vdir / "lesson.json") or self._load_json(project_dir / "lesson.json") or self._load_json(project_dir / "script.json")
        production = self._load_json(vdir / "production_result.json") or self._load_json(project_dir / "production_result.json")
        manifest = self._load_json(vdir / "frames" / "layout_manifest.json") or self._load_json(project_dir / "frames" / "layout_manifest.json")
        analysis_report = self._find_latest_analysis(vdir, project_dir)
        evals, _ = self.db.list_evaluations(run_id=run_id, page=1, page_size=50)
        matching_evals = [e for e in evals if e["version"] == version] or (evals if version == 1 else [])

        report_meta = self._report_metadata(matching_evals)
        scenes: list[SceneInfo] = []
        beats = (script or {}).get("beats") or []
        sb = self._load_json(vdir / "storyboard.json") or self._load_json(project_dir / "storyboard.json")
        sb_scenes = (sb or {}).get("scenes") or []
        analysis_scenes = (analysis_report or {}).get("scenes") or report_meta.get("scenes") or []
        weaknesses = self._weaknesses_for_version(matching_evals)
        reused_images = set((manifest or {}).get("reused_scene_images") or [])
        reused_audio = set((manifest or {}).get("reused_audio_scenes") or [])

        for idx, beat in enumerate(beats):
            a_scene = next((s for s in analysis_scenes if s.get("scene_index") == idx), {})
            sb_scene = sb_scenes[idx] if idx < len(sb_scenes) else {}
            image_file = vdir / "frames" / f"scene_{idx}.png"
            if not image_file.exists():
                image_file = project_dir / "frames" / f"scene_{idx}.png"
            scenes.append(
                SceneInfo(
                    scene_index=idx,
                    beat_type=beat.get("beat_type"),
                    start_seconds=a_scene.get("start_seconds"),
                    end_seconds=a_scene.get("end_seconds"),
                    duration_seconds=a_scene.get("duration_seconds") or beat.get("duration_seconds") or sb_scene.get("duration_seconds"),
                    narration=beat.get("narration", ""),
                    caption=beat.get("caption", ""),
                    visual_prompt=redact_sensitive(beat.get("visual_prompt", "")),
                    diagram_label=beat.get("diagram_label"),
                    image_url=self._artifact_url(image_file) if image_file.exists() else None,
                    motion_profile=(manifest or {}).get("motion_profile"),
                    transition=(manifest or {}).get("transition"),
                    reused_image=idx in reused_images,
                    reused_audio=idx in reused_audio,
                    weaknesses=[w for w in weaknesses if w.get("scene_index") == idx],
                )
            )

        siblings: list[VideoSummary] = []
        v1 = self._video_summary_for_version(run, 1)
        if v1:
            siblings.append(v1)
        vroot = project_dir / "versions"
        if vroot.exists():
            for vd in sorted(vroot.glob("v*")):
                if vd.is_dir() and vd.name[1:].isdigit():
                    sv = self._video_summary_for_version(run, int(vd.name[1:]))
                    if sv:
                        siblings.append(sv)

        return VideoDetail(
            **base.model_dump(),
            width=(analysis_report or {}).get("width") or report_meta.get("width"),
            height=(analysis_report or {}).get("height") or report_meta.get("height"),
            fps=(analysis_report or {}).get("fps") or report_meta.get("fps"),
            script=script,
            transcript=(analysis_report or {}).get("transcript"),
            scenes=scenes,
            evaluations=matching_evals,
            versions=siblings,
            assets_manifest=manifest,
        )

    def compare_videos(self, video_id: str, candidate_video_id: str) -> dict[str, Any]:
        base = self.get_video(video_id)
        cand = self.get_video(candidate_video_id)
        if base.run_id != cand.run_id:
            raise ControlCenterError(422, "incompatible_videos", "Version comparison requires two versions of the same run.")
        vdir = self._version_dir(Path(self.db.get_run(base.run_id)["run_dir"]), cand.version)
        comp = self._load_json(vdir / "version_comparison.json")
        base_beats = (base.script or {}).get("beats") or []
        cand_beats = (cand.script or {}).get("beats") or []
        beat_diffs = []
        for idx in range(max(len(base_beats), len(cand_beats))):
            b = base_beats[idx] if idx < len(base_beats) else {}
            c = cand_beats[idx] if idx < len(cand_beats) else {}
            beat_diffs.append(
                {
                    "scene_index": idx,
                    "narration_changed": b.get("narration") != c.get("narration"),
                    "caption_changed": b.get("caption") != c.get("caption"),
                    "visual_prompt_changed": b.get("visual_prompt") != c.get("visual_prompt"),
                    "base_narration": b.get("narration"),
                    "candidate_narration": c.get("narration"),
                    "base_caption": b.get("caption"),
                    "candidate_caption": c.get("caption"),
                    "base_visual_prompt": b.get("visual_prompt"),
                    "candidate_visual_prompt": c.get("visual_prompt"),
                }
            )
        return {
            "run_id": base.run_id,
            "base": base,
            "candidate": cand,
            "beat_differences": beat_diffs,
            "version_comparison": comp,
            "evaluation_comparison": self._compare_evaluation_tracks(base.evaluations, cand.evaluations),
        }

    # ── Revisions ─────────────────────────────────────────────────────────
    def list_revisions(self, run_id: str | None = None) -> list[RevisionSummary]:
        if run_id:
            run = self.db.get_run(run_id)
            if run is None:
                raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
            return self._revisions_for_run(run_id, Path(run["run_dir"]) if run["run_dir"] else None)
        runs, _ = self.db.list_runs(page=1, page_size=200)
        out: list[RevisionSummary] = []
        for r in runs:
            if r["run_dir"]:
                out.extend(self._revisions_for_run(r["run_id"], Path(r["run_dir"])))
        return out

    def start_revision(self, run_id: str, max_attempts: int = 1) -> dict[str, Any]:
        run = self.db.get_run(run_id)
        if run is None:
            raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
        if not run["has_video"] or not run["run_dir"]:
            raise ControlCenterError(422, "no_video", "Run has no rendered video to revise.")
        with self._lock:
            if run_id in self._workers and self._workers[run_id].is_alive():
                raise ControlCenterError(409, "run_busy", "Run already has an active worker.")
            thread = threading.Thread(target=self._revision_worker, args=(run_id, max_attempts), daemon=True)
            self._workers[run_id] = thread
            thread.start()
        return {"run_id": run_id, "status": "revision_started", "max_attempts": max_attempts}

    def _revision_worker(self, run_id: str, max_attempts: int) -> None:
        run_dir = Path(self.db.get_run(run_id)["run_dir"])
        self.db.update_run_fields(run_id, current_stage="revision")
        self.bus.publish_sync(run_id=run_id, event_type="revision.started", agent_id="revision_controller", status="running", data={"max_attempts": max_attempts})
        try:
            controller = RevisionController(self.settings)
            result = asyncio.run(controller.improve(run_dir, max_attempts=max_attempts))
            self.bus.publish_sync(
                run_id=run_id,
                event_type="revision.completed",
                agent_id="revision_controller",
                status=result.get("creative_status", "completed"),
                data={
                    "base_version": result.get("base_version"),
                    "best_version": result.get("best_version"),
                    "creative_status": result.get("creative_status"),
                    "stop_reason": result.get("stop_reason"),
                },
            )
            self.db.update_run_fields(run_id, current_stage="indexed")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.db.append_log(level="ERROR", logger="control_center.revision", message=message, run_id=run_id)
            self.bus.publish_sync(run_id=run_id, event_type="revision.failed", agent_id="revision_controller", status="failed", severity="error", data={"error": message})
        finally:
            with self._lock:
                self._workers.pop(run_id, None)

    # ── Helpers ───────────────────────────────────────────────────────────
    def _summary(self, row: dict) -> RunSummary:
        approval_status = None
        pending_id = None
        approvals, _ = self.db.list_approvals(run_id=row["run_id"], page=1, page_size=1)
        if approvals:
            approval_status = approvals[0]["status"]
            if approvals[0]["status"] == ApprovalStatus.PENDING.value:
                pending_id = approvals[0]["approval_id"]
        return RunSummary(
            run_id=row["run_id"],
            topic=row["topic"],
            execution_type=row["execution_type"],
            status=RunStatus(row["status"]),
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            duration_ms=row["duration_ms"],
            current_stage=row["current_stage"],
            cancel_requested=bool(row["cancel_requested"]),
            error=row["error"],
            has_video=bool(row["has_video"]),
            video_id=row["video_id"],
            publish_status=row["publish_status"],
            quality_approved=bool(row["quality_approved"]) if row["quality_approved"] is not None else None,
            approval_status=approval_status,
            pending_approval_id=pending_id,
        )

    def _video_summary_for_version(self, run: dict, version: int) -> VideoSummary | None:
        project_dir = Path(run["run_dir"])
        vdir = self._version_dir(project_dir, version)
        video_path = (vdir / "final.mp4").resolve()
        if not video_path.exists() or not video_path.is_relative_to(self.settings.output_dir.resolve()):
            return None
        prod = self._load_json(vdir / "production_result.json") or self._load_json(project_dir / "production_result.json") or {}
        lesson = self._load_json(vdir / "lesson.json") or self._load_json(project_dir / "lesson.json") or {}
        analysis = self._find_latest_analysis(vdir, project_dir) or {}
        evals, _ = self.db.list_evaluations(run_id=run["run_id"], page=1, page_size=10)
        ev = next((e for e in evals if e["version"] == version), None)
        duration = analysis.get("duration_seconds")
        if duration is None and ev:
            duration = (self._load_json(Path(ev["report_path"])) or {}).get("duration_seconds")
        appr, _ = self.db.list_approvals(run_id=run["run_id"], page=1, page_size=10)
        ap = next((a for a in appr if a["version"] == version), None)
        poster = project_dir / "tiktok_lesson.png"
        thumb = vdir / "frames" / "scene_0.png"
        if not thumb.exists():
            thumb = project_dir / "frames" / "scene_0.png"
        created = datetime.fromtimestamp(video_path.stat().st_mtime, tz=timezone.utc).isoformat()
        return VideoSummary(
            video_id=video_id_for(run["run_id"], version),
            run_id=run["run_id"],
            version=version,
            title=lesson.get("title") or run["topic"],
            topic=lesson.get("topic") or run["topic"],
            video_path=str(video_path),
            stream_url=self._artifact_url(video_path),
            poster_url=self._artifact_url(poster) if poster.exists() else None,
            thumbnail_url=self._artifact_url(thumb) if thumb.exists() else None,
            duration_seconds=duration,
            created_at=created,
            production_status=prod.get("publish_status") or run["publish_status"] or "rendered",
            evaluation_status=ev["decision_state"] if ev else "not_evaluated",
            approval_status=ap["status"] if ap else ("not_required" if run["status"] == "blocked" else "pending"),
            image_provider=prod.get("image_provider"),
            tts_provider=prod.get("tts_provider"),
        )

    @staticmethod
    def _parse_video_id(video_id: str) -> tuple[str, int]:
        if "__v" in video_id:
            run_id, suffix = video_id.rsplit("__v", 1)
            if suffix.isdigit():
                return run_id, int(suffix)
        return video_id, 1

    @staticmethod
    def _version_dir(project_dir: Path, version: int) -> Path:
        return project_dir if version <= 1 else project_dir / "versions" / f"v{version}"

    @staticmethod
    def _load_json(path: Path | None) -> dict[str, Any] | None:
        if path is None or not path.exists() or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _artifact_url(self, path: Path) -> str:
        rel = path.resolve().relative_to(self.settings.output_dir.resolve()).as_posix()
        return f"/api/v1/artifacts/{rel}"

    @staticmethod
    def _find_latest_analysis(vdir: Path, project_dir: Path) -> dict[str, Any] | None:
        for root in (vdir / "creative_analysis", project_dir / "creative_analysis"):
            if root.exists():
                reports = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
                for p in reports:
                    data = RunService._load_json(p)
                    if data and "scenes" in data:
                        return data
        return None

    @staticmethod
    def _report_metadata(evals: list[dict]) -> dict[str, Any]:
        if not evals:
            return {}
        raw = RunService._load_json(Path(evals[0]["report_path"]))
        if not raw:
            return {}
        meta: dict[str, Any] = {"scenes": []}
        for obs in raw.get("observations", []):
            if obs.get("kind") == "video_metadata" and obs.get("metric") == "container":
                match = re.match(r"(\d+)x(\d+)@([0-9.]+)fps", str(obs.get("value", "")))
                if match:
                    meta["width"] = int(match.group(1))
                    meta["height"] = int(match.group(2))
                    meta["fps"] = float(match.group(3))
            elif obs.get("kind") == "scene_boundary" and obs.get("scene_index") is not None:
                start = float(obs.get("start_seconds") or 0.0)
                end = float(obs.get("end_seconds") or start)
                meta["scenes"].append(
                    {
                        "scene_index": int(obs["scene_index"]),
                        "start_seconds": start,
                        "end_seconds": end,
                        "duration_seconds": round(end - start, 3),
                    }
                )
        meta["scenes"].sort(key=lambda s: s["scene_index"])
        return meta

    @staticmethod
    def _weaknesses_for_version(evals: list[dict]) -> list[dict[str, Any]]:
        weaknesses: list[dict[str, Any]] = []
        for ev in evals:
            path = Path(ev["report_path"])
            raw = RunService._load_json(path)
            if not raw:
                continue
            for finding in raw.get("findings", []):
                for w in finding.get("weaknesses", []):
                    weaknesses.append({**w, "dimension": finding.get("dimension")})
        return weaknesses

    @staticmethod
    def _compare_evaluation_tracks(base_evals: list[dict], cand_evals: list[dict]) -> dict[str, Any] | None:
        if not base_evals or not cand_evals:
            return None
        b, c = base_evals[0], cand_evals[0]
        deltas = {}
        for key in ("creative_score", "factual_score", "technical_score"):
            bv, cv = b.get(key), c.get(key)
            deltas[key] = {"base": bv, "candidate": cv, "delta": round(cv - bv, 2) if bv is not None and cv is not None else None}
        return {
            "base_report_id": b["report_id"],
            "candidate_report_id": c["report_id"],
            "base_decision": b["decision_state"],
            "candidate_decision": c["decision_state"],
            "score_deltas": deltas,
        }

    def _revisions_for_run(self, run_id: str, run_dir: Path | None) -> list[RevisionSummary]:
        if run_dir is None:
            return []
        out: list[RevisionSummary] = []
        result = self._load_json(run_dir / "creative_revision_result.json") or {}
        history = {h.get("target_version"): h for h in result.get("history", []) if isinstance(h, dict)}
        vroot = run_dir / "versions"
        if vroot.exists():
            for vdir in sorted(vroot.glob("v*")):
                if not vdir.is_dir() or not vdir.name[1:].isdigit():
                    continue
                target = int(vdir.name[1:])
                plan = self._load_json(vdir / "revision_plan.json")
                comp = self._load_json(vdir / "version_comparison.json")
                manifest = self._load_json(vdir / "frames" / "layout_manifest.json") or self._load_json(vdir / "assets_manifest.json") or {}
                hist = history.get(target, {})
                created = datetime.fromtimestamp(vdir.stat().st_mtime, tz=timezone.utc).isoformat()
                base_version = (comp or {}).get("base_version") or (plan or {}).get("base_version") or target - 1
                actions = (plan or {}).get("actions") or []
                reason = "; ".join(a.get("rationale") or a.get("description") or a.get("action_type", "") for a in actions[:3]) or "Creative revision"
                out.append(
                    RevisionSummary(
                        revision_id=f"rev_{run_id}_v{target}",
                        run_id=run_id,
                        base_version=base_version,
                        target_version=target,
                        created_at=created,
                        reason=reason[:500],
                        status="accepted" if (comp or {}).get("accepted") else ("planned" if plan else "unknown"),
                        accepted=(comp or {}).get("accepted"),
                        requires_human_review=bool((comp or {}).get("requires_human_review", True)),
                        regenerated_scenes=manifest.get("generated_scene_images") or hist.get("regenerated_scenes") or [],
                        reused_scene_images=manifest.get("reused_scene_images") or hist.get("reused_scene_images") or [],
                        reused_audio_scenes=manifest.get("reused_audio_scenes") or [],
                        plan=plan,
                        comparison=comp,
                        errors=hist.get("errors") or [],
                    )
                )
        return out

    def _list_artifacts(self, run_dir: Path) -> list[dict[str, Any]]:
        artifacts: list[dict[str, Any]] = []
        root = self.settings.output_dir.resolve()
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                continue
            try:
                st = resolved.stat()
            except OSError:
                continue
            artifacts.append(
                {
                    "name": path.name,
                    "relative_path": resolved.relative_to(root).as_posix(),
                    "url": f"/api/v1/artifacts/{resolved.relative_to(root).as_posix()}",
                    "size_bytes": st.st_size,
                    "kind": path.suffix.lower().lstrip("."),
                    "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
            if len(artifacts) >= 300:
                break
        return artifacts
