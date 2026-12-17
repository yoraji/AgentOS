import json
import os
import tempfile
from pathlib import Path

from app.agent.creative.contracts import EvaluationReport
from app.agent.creative.evaluator import EvaluationEngine
from app.agent.creative.gates import evaluate_gate
from app.config import Settings, get_settings
from app.control_center.contracts import EvaluationDetail, EvaluationSummary, Page
from app.control_center.database import ControlCenterDB
from app.control_center.events import EventBus
from app.control_center.indexer import ArtifactIndexer, video_id_for
from app.control_center.security import ControlCenterError


class EvaluationService:
    def __init__(
        self,
        db: ControlCenterDB,
        bus: EventBus,
        settings: Settings | None = None,
        engine: EvaluationEngine | None = None,
    ) -> None:
        self.db = db
        self.bus = bus
        self.settings = settings or get_settings()
        self.engine = engine or EvaluationEngine(self.settings)

    async def evaluate_run(
        self,
        run_id: str,
        *,
        video_path: Path | None = None,
        version: int = 1,
        profile_id: str | None = None,
        require_narration: bool = False,
    ) -> EvaluationDetail:
        run = self.db.get_run(run_id)
        if run is None:
            raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
        target = video_path or self._resolve_run_video(run, version)
        if target is None or not target.exists():
            raise ControlCenterError(404, "no_video", f"Run '{run_id}' has no rendered video to evaluate.")

        self.bus.publish_sync(
            run_id=run_id,
            event_type="evaluation.started",
            agent_id="evaluation_engine",
            status="running",
            data={"video_path": str(target), "version": version, "profile_id": profile_id},
        )
        try:
            work_dir = Path(run["run_dir"]) / "creative_analysis" if run["run_dir"] else None
            report, decision = await self.engine.evaluate_video(
                target,
                profile_id=profile_id,
                require_narration=require_narration,
                work_dir=work_dir,
                version=version,
            )
            saved_path = self._persist_report(report)
            vid = video_id_for(run_id, version)
            self._index_report(report, run_id, saved_path)
            self.bus.publish_sync(
                run_id=run_id,
                event_type="evaluation.completed",
                agent_id="evaluation_engine",
                status=report.decision_state.value,
                severity="warning" if report.decision_state.value in ("improvement_required", "blocked_by_quality_gate") else "info",
                data={
                    "report_id": report.report_id,
                    "decision_state": report.decision_state.value,
                    "publish_status": report.publish_status,
                    "creative_score": report.track_scores.creative_quality,
                    "factual_score": report.track_scores.factual_integrity,
                    "technical_score": report.track_scores.technical_correctness,
                    "blocking_failure_ids": decision.blocking_failure_ids,
                },
            )
            if report.publish_status == "blocked_by_quality_gate":
                self.db.update_run_fields(run_id, publish_status="blocked_by_quality_gate")
            return EvaluationDetail(
                **self._summary_fields(self.db.get_evaluation(report.report_id)),
                report=report.model_dump(mode="json"),
                gate=decision.model_dump(mode="json"),
                video_stream_url=f"/api/v1/artifacts/{target.resolve().relative_to(self.settings.output_dir.resolve()).as_posix()}",
            )
        except ControlCenterError:
            raise
        except Exception as exc:
            self.bus.publish_sync(
                run_id=run_id,
                event_type="evaluation.failed",
                agent_id="evaluation_engine",
                status="failed",
                severity="error",
                data={"error": f"{type(exc).__name__}: {exc}"},
            )
            raise ControlCenterError(500, "evaluation_failed", f"Video evaluation failed: {exc}") from exc

    def list_evaluations(
        self,
        *,
        run_id: str | None = None,
        video_id: str | None = None,
        decision_state: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> Page[EvaluationSummary]:
        rows, total = self.db.list_evaluations(
            run_id=run_id, video_id=video_id, decision_state=decision_state, page=page, page_size=page_size
        )
        return Page(
            items=[EvaluationSummary(**self._summary_fields(r)) for r in rows],
            total=total,
            page=max(1, page),
            page_size=max(1, min(200, page_size)),
        )

    def get_evaluation(self, report_id: str) -> EvaluationDetail:
        row = self.db.get_evaluation(report_id)
        if row is None:
            raise ControlCenterError(404, "not_found", f"Unknown evaluation '{report_id}'.")
        path = Path(row["report_path"])
        if not path.exists():
            raise ControlCenterError(404, "artifact_missing", f"Evaluation report file missing: {path.name}")
        try:
            report = EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ControlCenterError(500, "corrupt_report", f"Stored evaluation report failed validation: {exc}") from exc
        gate = evaluate_gate(report)
        video_url = self._video_url_for(row["run_id"], row["version"])
        return EvaluationDetail(
            **self._summary_fields(row),
            report=report.model_dump(mode="json"),
            gate=gate.model_dump(mode="json"),
            video_stream_url=video_url,
        )

    def _persist_report(self, report: EvaluationReport) -> Path:
        out_dir = self.settings.output_dir / "evaluations"
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"{report.report_id}.json"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{report.report_id}.", suffix=".tmp", dir=str(out_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(report.model_dump_json(indent=2))
            os.replace(tmp_name, dest)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return dest.resolve()

    def _index_report(self, report: EvaluationReport, run_id: str, path: Path) -> None:
        tracks = report.track_scores
        evaluated = sum(1 for f in report.findings if f.state.value == "evaluated")
        self.db.upsert_evaluation(
            report_id=report.report_id,
            run_id=run_id,
            video_id=video_id_for(run_id, report.version),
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
            report_path=str(path),
        )

    @staticmethod
    def _summary_fields(row: dict) -> dict:
        return {
            "report_id": row["report_id"],
            "run_id": row["run_id"],
            "video_id": row["video_id"],
            "version": row["version"],
            "created_at": row["created_at"],
            "decision_state": row["decision_state"],
            "publish_status": row["publish_status"],
            "creative_score": row["creative_score"],
            "factual_score": row["factual_score"],
            "technical_score": row["technical_score"],
            "evaluated_dimensions": row["evaluated_dimensions"],
            "total_dimensions": 12,
            "critical_failures": row["critical_failures"],
            "evaluator_model": row["evaluator_model"],
        }

    def _resolve_run_video(self, run: dict, version: int) -> Path | None:
        if not run["run_dir"]:
            return None
        base = Path(run["run_dir"]).resolve()
        candidate = (base / "final.mp4") if version <= 1 else (base / "versions" / f"v{version}" / "final.mp4")
        resolved = candidate.resolve()
        if resolved.is_relative_to(self.settings.output_dir.resolve()) and resolved.exists():
            return resolved
        return None

    def _video_url_for(self, run_id: str | None, version: int) -> str | None:
        if not run_id:
            return None
        run = self.db.get_run(run_id)
        if not run:
            return None
        path = self._resolve_run_video(run, version)
        if path is None:
            return None
        return f"/api/v1/artifacts/{path.relative_to(self.settings.output_dir.resolve()).as_posix()}"
