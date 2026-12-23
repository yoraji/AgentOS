import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.creative.contracts import EvaluationReport
from app.config import Settings, get_settings
from app.control_center.contracts import ApprovalStatus, RunStatus
from app.control_center.database import ControlCenterDB, utc_now

RUN_DIR_PATTERN = re.compile(r"^(20\d{6})-(\d{6})-(.+)$")


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def parse_run_timestamp(run_id: str) -> str:
    match = RUN_DIR_PATTERN.match(run_id)
    if match:
        try:
            dt = datetime.strptime(f"{match.group(1)}{match.group(2)}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except ValueError:
            pass
    return utc_now()


def video_id_for(run_id: str, version: int = 1) -> str:
    return run_id if version <= 1 else f"{run_id}__v{version}"


class ArtifactIndexer:
    def __init__(self, db: ControlCenterDB, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()

    def scan_all(self) -> dict[str, int]:
        stats = {"runs_indexed": 0, "events_indexed": 0, "evaluations_indexed": 0, "approvals_created": 0}
        output_dir = self.settings.output_dir
        if not output_dir.exists():
            return stats

        with self.db._session(write=True):
            for entry in sorted(output_dir.iterdir()):
                if not entry.is_dir() or not RUN_DIR_PATTERN.match(entry.name):
                    continue
                if self._index_run(entry, stats):
                    stats["runs_indexed"] += 1

            eval_root = output_dir / "evaluations"
            if eval_root.exists():
                for report_file in sorted(eval_root.rglob("*.json")):
                    if self._index_evaluation_file(report_file):
                        stats["evaluations_indexed"] += 1

            self._ensure_approvals(stats)
        return stats

    def _index_run(self, run_dir: Path, stats: dict[str, int]) -> bool:
        run_id = run_dir.name
        manifest_path = run_dir / "investigation.json"
        if manifest_path.exists():
            return self._index_investigation(run_dir, manifest_path)
        if (run_dir / "scout.json").exists():
            # A Content Scout run, not a reel: indexed from its own manifest, never as a legacy pipeline run.
            return self._index_investigation(run_dir, run_dir / "scout.json", execution_type="scout",
                                             topic="Content Scout")
        orch_path = run_dir / "orchestrator_result.json"
        marker = orch_path if orch_path.exists() else run_dir / "lesson.json"
        if not marker.exists():
            marker = run_dir
        try:
            st = marker.stat()
        except OSError:
            return False
        meta_key = str(run_dir.resolve())
        existing_meta = self.db.get_index_meta(meta_key)
        already_indexed = self.db.get_run(run_id) is not None
        if existing_meta and existing_meta[0] == st.st_mtime_ns and existing_meta[1] == st.st_size and already_indexed:
            return False

        orch = _read_json(orch_path) if orch_path.exists() else None
        lesson = _read_json(run_dir / "lesson.json")
        storyboard = _read_json(run_dir / "storyboard.json")
        story = _read_json(run_dir / "story.json")
        brief = _read_json(run_dir / "research_brief.json")

        execution_type = "pipeline" if isinstance(orch, dict) else "legacy"
        topic = self._extract_topic(run_id, orch, lesson, storyboard, story, brief)
        quality_reports = self._load_quality_reports(run_dir, orch)
        production = None
        if isinstance(orch, dict) and isinstance(orch.get("production"), dict):
            production = orch["production"]
        else:
            prod_file = _read_json(run_dir / "production_result.json")
            if isinstance(prod_file, dict):
                production = prod_file

        video_path = self._find_video(run_dir, production)
        has_video = video_path is not None
        latest_quality = quality_reports[-1] if quality_reports else None
        quality_approved = bool(latest_quality.get("approved")) if latest_quality else None

        publish_status = None
        if isinstance(orch, dict):
            publish_status = orch.get("publish_status")
        elif isinstance(production, dict):
            publish_status = production.get("publish_status")
        elif has_video:
            publish_status = "pending_human_approval"

        if isinstance(orch, dict):
            status = self._status_from_pipeline(publish_status, quality_approved, has_video)
        elif has_video or quality_approved:
            status = RunStatus.WAITING_FOR_APPROVAL if has_video else RunStatus.COMPLETED
            publish_status = publish_status or ("pending_human_approval" if has_video else None)
        elif latest_quality is not None and not quality_approved:
            status = RunStatus.BLOCKED
            publish_status = "blocked_by_quality_gate"
        else:
            status = RunStatus.FAILED

        created_at = parse_run_timestamp(run_id)
        completed_at = self._completed_timestamp(run_dir, created_at)
        duration_ms = None
        try:
            delta_ms = max(
                0.0,
                (datetime.fromisoformat(completed_at) - datetime.fromisoformat(created_at)).total_seconds() * 1000.0,
            )
            duration_ms = delta_ms if delta_ms <= 6 * 3600 * 1000 else None
        except ValueError:
            pass

        self.db.create_run(
            run_id,
            topic,
            execution_type,
            str(run_dir.resolve()),
            status=status,
            indexed_from_disk=True,
            created_at=created_at,
        )
        self.db.update_run_fields(
            run_id,
            status=status.value,
            current_stage="indexed",
            run_dir=str(run_dir.resolve()),
            has_video=has_video,
            video_id=video_id_for(run_id, 1) if has_video else None,
            publish_status=publish_status,
            quality_approved=quality_approved,
        )
        with self.db._session(write=True) as conn:
            conn.execute(
                "UPDATE runs SET started_at=COALESCE(started_at, ?), completed_at=COALESCE(completed_at, ?), duration_ms=COALESCE(duration_ms, ?), updated_at=? WHERE run_id=?",
                (created_at, completed_at, duration_ms, utc_now(), run_id),
            )

        if not already_indexed:
            stats["events_indexed"] += self._index_historical_events(run_id, run_dir, orch, quality_reports, has_video)

        self._index_revisions(run_id, run_dir)
        self.db.set_index_meta(meta_key, st.st_mtime_ns, st.st_size, "run")
        return True

    def _index_investigation(
        self, run_dir: Path, manifest_path: Path, execution_type: str = "investigation", topic: str | None = None,
    ) -> bool:
        """Runs with their own manifest (investigations, scouts): status comes from it, never from guesses."""
        run_id = run_dir.name
        if self.db.get_run(run_id) is not None:
            return False
        manifest = _read_json(manifest_path)
        if not isinstance(manifest, dict):
            return False
        # A run that was queued or running when the server stopped did not finish.
        status = {"completed": RunStatus.COMPLETED, "cancelled": RunStatus.CANCELLED}.get(
            str(manifest.get("status")), RunStatus.FAILED)
        created_at = manifest.get("created_at") or parse_run_timestamp(run_id)
        self.db.create_run(run_id, topic or str(manifest.get("subject") or run_id), execution_type, str(run_dir.resolve()),
                           status=status, indexed_from_disk=True, created_at=created_at)
        completed_at = manifest.get("completed_at")
        duration_ms = None
        if completed_at:
            try:
                duration_ms = max(0.0, (datetime.fromisoformat(completed_at) - datetime.fromisoformat(created_at)).total_seconds() * 1000)
            except ValueError:
                pass
        with self.db._session(write=True) as conn:
            conn.execute(
                "UPDATE runs SET started_at=?, completed_at=?, duration_ms=?, error=?, current_stage='indexed', updated_at=? WHERE run_id=?",
                (created_at, completed_at, duration_ms, manifest.get("error"), utc_now(), run_id),
            )
        return True

    @staticmethod
    def _extract_topic(
        run_id: str,
        orch: Any,
        lesson: Any,
        storyboard: Any,
        story: Any,
        brief: Any,
    ) -> str:
        for payload in (lesson, brief, storyboard, story):
            if isinstance(payload, dict) and payload.get("topic"):
                return str(payload["topic"])[:300]
        if isinstance(orch, dict):
            for key in ("research", "script"):
                sub = orch.get(key)
                if isinstance(sub, dict) and sub.get("topic"):
                    return str(sub["topic"])[:300]
        match = RUN_DIR_PATTERN.match(run_id)
        slug = match.group(3) if match else run_id
        return slug.replace("-", " ").strip() or run_id

    @staticmethod
    def _load_quality_reports(run_dir: Path, orch: Any) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for path in sorted(run_dir.glob("quality_report_*.json")):
            data = _read_json(path)
            if isinstance(data, dict):
                reports.append({"file": path.name, **data})
        legacy = _read_json(run_dir / "quality_report.json")
        if isinstance(legacy, dict):
            reports.append({"file": "quality_report.json", **legacy})
        if not reports and isinstance(orch, dict) and isinstance(orch.get("quality"), dict):
            reports.append({"file": "orchestrator_result.json", **orch["quality"]})
        return reports

    @staticmethod
    def _find_video(run_dir: Path, production: dict[str, Any] | None) -> Path | None:
        for name in ("final.mp4", "lesson_video.mp4", "video.mp4"):
            candidate = run_dir / name
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
        if production and production.get("video_path"):
            candidate = Path(str(production["video_path"]))
            if candidate.exists() and candidate.is_file() and candidate.resolve().is_relative_to(run_dir.resolve()):
                return candidate.resolve()
        return None

    @staticmethod
    def _status_from_pipeline(publish_status: Any, quality_approved: bool | None, has_video: bool) -> RunStatus:
        if publish_status == "draft_needs_review":
            return RunStatus.COMPLETED
        if publish_status == "blocked_by_quality_gate" or quality_approved is False:
            return RunStatus.BLOCKED
        if has_video and publish_status == "pending_human_approval":
            return RunStatus.WAITING_FOR_APPROVAL
        return RunStatus.COMPLETED

    @staticmethod
    def _completed_timestamp(run_dir: Path, created_at: str) -> str:
        candidates = [
            run_dir / "orchestrator_result.json",
            run_dir / "production_result.json",
            run_dir / "final.mp4",
            run_dir / "lesson_video.mp4",
            run_dir / "lesson.json",
            run_dir / "storyboard.json",
            run_dir / "story.json",
            run_dir / "voiceover.wav",
            *run_dir.glob("quality_report*.json"),
        ]
        mtimes: list[float] = []
        for path in candidates:
            try:
                if path.is_file():
                    mtimes.append(path.stat().st_mtime)
            except OSError:
                continue
        if not mtimes:
            return created_at
        return datetime.fromtimestamp(max(mtimes), tz=timezone.utc).isoformat()

    def _index_historical_events(
        self,
        run_id: str,
        run_dir: Path,
        orch: Any,
        quality_reports: list[dict[str, Any]],
        has_video: bool,
    ) -> int:
        count = 0
        base_ts = parse_run_timestamp(run_id)
        trace = _read_json(run_dir / "react_trace.json")
        if not isinstance(trace, list) and isinstance(orch, dict):
            trace = orch.get("react_trace")
        if isinstance(trace, list):
            for step in trace:
                if not isinstance(step, dict):
                    continue
                idx = step.get("step") or step.get("index") or 0
                action = step.get("action")
                status = str(step.get("status", "success"))
                severity = "error" if status == "error" else ("info" if status == "final" else "info")
                try:
                    self.db.append_event(
                        run_id=run_id,
                        event_type="tool.execution_completed" if action and status != "error" else (
                            "tool.execution_failed" if action else "agent.decision_recorded"
                        ),
                        agent_id="ResearchAgent",
                        status=status,
                        severity=severity,
                        data={
                            "step": idx,
                            "tool_name": action,
                            "decision_summary": step.get("thought", ""),
                            "arguments": step.get("arguments") or {},
                            "observation_summary": step.get("observation", ""),
                            "latency_ms": step.get("latency_ms", 0.0),
                            "source_file": "react_trace.json",
                        },
                        provenance="historical_artifact",
                        event_id=f"hist_{run_id}_react_{idx}",
                        timestamp=base_ts,
                    )
                    count += 1
                except sqlite3.IntegrityError:
                    pass

        for idx, qr in enumerate(quality_reports):
            try:
                self.db.append_event(
                    run_id=run_id,
                    event_type="run.stage_completed",
                    agent_id="QualityAgent",
                    status="completed" if qr.get("approved") or qr.get("draft") else "blocked",
                    severity="info" if qr.get("approved") or qr.get("draft") else "warning",
                    data={
                        "stage": "quality_gate",
                        "approved": qr.get("approved"),
                        "fact_check_score": qr.get("fact_check_score"),
                        "originality_score": qr.get("originality_score"),
                        "script_score": qr.get("script_score"),
                        "issues": qr.get("issues", []),
                        "source_file": qr.get("file"),
                    },
                    provenance="historical_artifact",
                    event_id=f"hist_{run_id}_quality_{idx}",
                    timestamp=base_ts,
                )
                count += 1
            except sqlite3.IntegrityError:
                pass

        if has_video:
            try:
                self.db.append_event(
                    run_id=run_id,
                    event_type="artifact.created",
                    agent_id="ProductionAgent",
                    status="completed",
                    data={"artifact_type": "video", "source_file": "final.mp4"},
                    provenance="historical_artifact",
                    event_id=f"hist_{run_id}_video",
                    timestamp=base_ts,
                )
                count += 1
            except sqlite3.IntegrityError:
                pass
        return count

    def _index_revisions(self, run_id: str, run_dir: Path) -> None:
        versions_dir = run_dir / "versions"
        if not versions_dir.exists():
            return
        for vdir in sorted(versions_dir.glob("v*")):
            if not vdir.is_dir():
                continue
            try:
                version = int(vdir.name[1:])
            except ValueError:
                continue
            plan = _read_json(vdir / "revision_plan.json")
            comp = _read_json(vdir / "version_comparison.json")
            manifest = _read_json(vdir / "frames" / "layout_manifest.json") or _read_json(vdir / "assets_manifest.json")
            self.db.append_event(
                run_id=run_id,
                event_type="revision.completed" if comp else "revision.started",
                agent_id="creative_revision_controller",
                status="accepted" if isinstance(comp, dict) and comp.get("accepted") else "recorded",
                data={
                    "base_version": comp.get("base_version") if isinstance(comp, dict) else version - 1,
                    "target_version": version,
                    "accepted": comp.get("accepted") if isinstance(comp, dict) else None,
                    "plan_id": plan.get("plan_id") if isinstance(plan, dict) else None,
                    "regenerated_scenes": manifest.get("generated_scene_images", []) if isinstance(manifest, dict) else [],
                    "reused_scene_images": manifest.get("reused_scene_images", []) if isinstance(manifest, dict) else [],
                },
                provenance="historical_artifact",
                event_id=f"hist_{run_id}_rev_v{version}",
                timestamp=parse_run_timestamp(run_id),
            ) if self.db.get_run(run_id) and not self._event_exists(f"hist_{run_id}_rev_v{version}") else None

    def _event_exists(self, event_id: str) -> bool:
        with self.db._session() as conn:
            return conn.execute("SELECT 1 FROM run_events WHERE event_id=?", (event_id,)).fetchone() is not None

    def _index_evaluation_file(self, report_file: Path) -> bool:
        raw = _read_json(report_file)
        if not isinstance(raw, dict) or "report_id" not in raw or "observations" not in raw:
            return False
        try:
            report = EvaluationReport.model_validate(raw)
        except Exception:
            return False
        try:
            st = report_file.stat()
        except OSError:
            return False
        key = str(report_file.resolve())
        meta = self.db.get_index_meta(key)
        if meta and meta[0] == st.st_mtime_ns and meta[1] == st.st_size:
            return False

        run_id = self._resolve_run_for_report(report)
        tracks = report.track_scores
        evaluated = sum(1 for f in report.findings if f.state.value == "evaluated")
        self.db.upsert_evaluation(
            report_id=report.report_id,
            run_id=run_id,
            video_id=report.video_id,
            version=report.version,
            created_at=report.created_at,
            decision_state=report.decision_state.value,
            publish_status=report.publish_status,
            creative_score=tracks.creative_quality,
            factual_score=tracks.factual_integrity,
            technical_score=tracks.technical_correctness,
            evaluated_dimensions=evaluated,
            critical_failures=len(report.critical_failures),
            evaluator_model=report.evaluator.model_name,
            report_path=key,
        )
        self.db.set_index_meta(key, st.st_mtime_ns, st.st_size, "evaluation")
        return True

    def _resolve_run_for_report(self, report: EvaluationReport) -> str | None:
        vid = report.video_id
        if self.db.get_run(vid):
            return vid
        rows, _ = self.db.list_runs(page=1, page_size=200)
        for row in rows:
            run_id = row["run_id"]
            if vid.startswith(run_id):
                return run_id
        return None

    def _ensure_approvals(self, stats: dict[str, int]) -> None:
        waiting, _ = self.db.list_runs(status=RunStatus.WAITING_FOR_APPROVAL, page=1, page_size=200)
        completed, _ = self.db.list_runs(status=RunStatus.COMPLETED, page=1, page_size=200)
        runs = [r for r in (*waiting, *completed) if r["has_video"] or (r["run_dir"] and (Path(r["run_dir"]) / "approval.json").exists())]
        for run in runs:
            approval_id = f"apr_{run['run_id']}_v1"
            if self.db.get_approval(approval_id):
                continue
            evals, _ = self.db.list_evaluations(run_id=run["run_id"], page=1, page_size=1)
            reason = "Rendered video meets pre-production quality gate and awaits mandatory human publishing review."
            if evals and evals[0]["decision_state"] != "evaluation_passed":
                reason = f"Post-render evaluation state is '{evals[0]['decision_state']}'; human review required before publishing."
            approval_file = Path(run["run_dir"]) / "approval.json" if run["run_dir"] else None
            existing = _read_json(approval_file) if approval_file else None
            if isinstance(existing, dict) and existing.get("status") in {s.value for s in ApprovalStatus}:
                if existing["status"] != ApprovalStatus.PENDING.value and existing.get("decision"):
                    self.db.create_approval(
                        approval_id=approval_id,
                        run_id=run["run_id"],
                        video_id=run["video_id"] or run["run_id"],
                        version=int(existing.get("version") or 1),
                        reason=reason,
                        proposed_action="review_video_for_manual_tiktok_publish",
                        requested_at=run["completed_at"] or run["created_at"],
                    )
                    self.db.decide_approval(
                        approval_id,
                        status=str(existing["status"]),
                        decision=str(existing["decision"]),
                        actor_id=str(existing.get("actor_id") or "owner"),
                        explanation=str(existing.get("explanation") or ""),
                    )
                    if existing["status"] == ApprovalStatus.APPROVED.value:
                        self.db.transition_run(run["run_id"], RunStatus.COMPLETED)
                    continue
            self.db.create_approval(
                approval_id=approval_id,
                run_id=run["run_id"],
                video_id=run["video_id"] or run["run_id"],
                version=1,
                reason=reason,
                proposed_action="review_video_for_manual_tiktok_publish",
                requested_at=run["completed_at"] or run["created_at"],
            )
            stats["approvals_created"] += 1
