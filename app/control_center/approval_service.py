import json
from pathlib import Path

from app.config import Settings, get_settings
from app.control_center.contracts import (
    ApprovalDecision,
    ApprovalDecisionRequest,
    ApprovalStatus,
    ApprovalSummary,
    Page,
    RunStatus,
)
from app.control_center.database import ControlCenterDB
from app.control_center.events import EventBus
from app.control_center.security import ControlCenterError


class ApprovalService:
    def __init__(self, db: ControlCenterDB, bus: EventBus, settings: Settings | None = None) -> None:
        self.db = db
        self.bus = bus
        self.settings = settings or get_settings()

    def list_approvals(
        self,
        *,
        status: ApprovalStatus | None = None,
        run_id: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> Page[ApprovalSummary]:
        rows, total = self.db.list_approvals(
            status=status.value if status else None, run_id=run_id, page=page, page_size=page_size
        )
        return Page(
            items=[self._enrich(r) for r in rows],
            total=total,
            page=max(1, page),
            page_size=max(1, min(200, page_size)),
        )

    def get_approval(self, approval_id: str) -> ApprovalSummary:
        row = self.db.get_approval(approval_id)
        if row is None:
            raise ControlCenterError(404, "not_found", f"Unknown approval '{approval_id}'.")
        return self._enrich(row)

    def decide(self, approval_id: str, request: ApprovalDecisionRequest) -> ApprovalSummary:
        if not request.confirm:
            raise ControlCenterError(
                422,
                "confirmation_required",
                "Consequential approval decisions require confirm=true.",
            )
        existing = self.db.get_approval(approval_id)
        if existing is None:
            raise ControlCenterError(404, "not_found", f"Unknown approval '{approval_id}'.")

        status_map = {
            ApprovalDecision.APPROVE: ApprovalStatus.APPROVED,
            ApprovalDecision.REJECT: ApprovalStatus.REJECTED,
            ApprovalDecision.REQUEST_REVISION: ApprovalStatus.REVISION_REQUESTED,
        }
        event_map = {
            ApprovalDecision.APPROVE: "approval.granted",
            ApprovalDecision.REJECT: "approval.rejected",
            ApprovalDecision.REQUEST_REVISION: "approval.revision_requested",
        }
        new_status = status_map[request.decision]
        row = self.db.decide_approval(
            approval_id,
            status=new_status.value,
            decision=request.decision.value,
            actor_id=request.actor_id,
            explanation=request.explanation,
        )

        run_id = row["run_id"]
        run = self.db.get_run(run_id)
        if new_status == ApprovalStatus.APPROVED and run and run["status"] == RunStatus.WAITING_FOR_APPROVAL.value:
            self.db.transition_run(run_id, RunStatus.COMPLETED)

        if run and run["run_dir"]:
            approval_path = Path(run["run_dir"]) / "approval.json"
            tmp_path = approval_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(
                    {
                        "approval_id": approval_id,
                        "run_id": run_id,
                        "version": row["version"],
                        "status": new_status.value,
                        "decision": request.decision.value,
                        "actor_id": request.actor_id,
                        "explanation": request.explanation,
                        "requested_at": row["requested_at"],
                        "decided_at": row["decided_at"],
                        "publishing": "manual_only_no_autonomous_posting",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_path.replace(approval_path)

        self.bus.publish_sync(
            run_id=run_id,
            event_type=event_map[request.decision],
            status=new_status.value,
            severity="info" if new_status == ApprovalStatus.APPROVED else "warning",
            data={
                "approval_id": approval_id,
                "decision": request.decision.value,
                "actor_id": request.actor_id,
                "explanation": request.explanation,
                "version": row["version"],
            },
        )
        return self._enrich(row)

    def _enrich(self, row: dict) -> ApprovalSummary:
        run = self.db.get_run(row["run_id"])
        evals, _ = self.db.list_evaluations(run_id=row["run_id"], page=1, page_size=5)
        matching_eval = next((e for e in evals if e["version"] == row["version"]), evals[0] if evals else None)
        critical: list[dict] = []
        if matching_eval:
            path = Path(matching_eval["report_path"])
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    critical = raw.get("critical_failures", [])[:10]
                except (OSError, json.JSONDecodeError):
                    pass
        warnings: list[str] = []
        if run and run["error"]:
            warnings.append(str(run["error"]))
        return ApprovalSummary(
            approval_id=row["approval_id"],
            run_id=row["run_id"],
            video_id=row["video_id"],
            version=row["version"],
            status=ApprovalStatus(row["status"]),
            reason=row["reason"],
            proposed_action=row["proposed_action"],
            requested_at=row["requested_at"],
            decided_at=row["decided_at"],
            actor_id=row["actor_id"],
            decision=ApprovalDecision(row["decision"]) if row["decision"] else None,
            explanation=row["explanation"],
            topic=run["topic"] if run else None,
            has_video=bool(run and run["has_video"]),
            decision_state=matching_eval["decision_state"] if matching_eval else None,
            creative_score=matching_eval["creative_score"] if matching_eval else None,
            factual_score=matching_eval["factual_score"] if matching_eval else None,
            technical_score=matching_eval["technical_score"] if matching_eval else None,
            critical_failures=critical,
            warnings=warnings,
        )
