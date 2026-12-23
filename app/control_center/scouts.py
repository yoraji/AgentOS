"""Content Scout runs on top of the existing run, event and SSE machinery.

A scout run is a run with ``execution_type="scout"`` that executes only the ContentScout. Its files live in
``output/<run_id>/``: ``scout.json`` (manifest and status) and ``scout_result.json`` (the shortlist). Events stream
through the same ``/runs/{run_id}/stream`` endpoint as every other run. One scout runs at a time: each run spends
model calls and OpenAlex credits, so a double click must not start two. The Scout never starts a reel.
"""

import asyncio
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.control_center.contracts import Page, RunStatus, StrictModel
from app.control_center.database import ControlCenterDB
from app.control_center.events import EventBus
from app.control_center.security import ControlCenterError, redact_sensitive
from app.schemas import ScoutResult

SCOUT = "scout"
MANIFEST = "scout.json"
RESULT = "scout_result.json"


class ScoutRunSummary(StrictModel):
    run_id: str
    status: str
    created_at: str
    completed_at: str | None = None
    duration_ms: float | None = None
    current_stage: str | None = None
    cancel_requested: bool = False
    error: str | None = None
    pick_count: int | None = None
    candidates_seen: int | None = None
    decision_mode: str | None = None


class ScoutRunDetail(ScoutRunSummary):
    result: ScoutResult | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def stage_for(event_type: str, data: dict[str, Any]) -> str | None:
    """The scout stage a ReAct event belongs to, for the run's current_stage."""
    if event_type == "tool.execution_started":
        return {
            "gather_candidates": "gathering", "search_fresh_research": "searching",
            "check_evidence_depth": "checking_evidence", "check_past_runs": "checking_repeats",
            "check_performance": "checking_performance", "propose_angle": "proposing",
        }.get(str(data.get("tool_name")))
    if event_type in ("agent.final_rejected", "agent.final_accepted"):
        return "finishing"
    return None


class ScoutService:
    def __init__(self, db: ControlCenterDB, bus: EventBus, settings: Settings) -> None:
        self.db = db
        self.bus = bus
        self.settings = settings
        self._lock = threading.RLock()
        self._active: dict[str, threading.Event] = {}

    # ── Start / cancel ───────────────────────────────────────────────────
    def _allocate(self) -> str:
        base = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-scout"
        candidate, n = base, 1
        while self.db.get_run(candidate) is not None or (self.settings.output_dir / candidate).exists():
            candidate, n = f"{base}-{n}", n + 1
        return candidate

    def start(self) -> ScoutRunSummary:
        with self._lock:
            if self._active:
                running = next(iter(self._active))
                raise ControlCenterError(409, "scout_running", f"A scout is already running: {running}.")
            run_id = self._allocate()
            run_dir = self.settings.output_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            _write(run_dir / MANIFEST, {"run_id": run_id, "created_at": _now(), "status": "queued"})
            self.db.create_run(run_id, "Content Scout", SCOUT, str(run_dir.resolve()), status=RunStatus.CREATED)
            self.db.transition_run(run_id, RunStatus.QUEUED)
            cancel = threading.Event()
            self._active[run_id] = cancel
        self.bus.publish_sync(run_id=run_id, event_type="run.created", status="queued", agent_id="content_scout",
                              data={"execution_type": SCOUT})
        threading.Thread(target=self._worker, args=(run_id, cancel), name=f"agentos-scout-{run_id[:20]}",
                         daemon=True).start()
        return self.summary(run_id)

    def cancel(self, run_id: str) -> ScoutRunSummary:
        self._dir(run_id)
        row = self.db.get_run(run_id)
        if row["status"] in ("completed", "failed", "cancelled", "blocked"):
            raise ControlCenterError(409, "already_finished", f"Scout is {row['status']}.")
        self.db.request_cancel(run_id)
        with self._lock:
            flag = self._active.get(run_id)
        if flag is not None:
            flag.set()
        self.bus.publish_sync(run_id=run_id, event_type="run.cancel_requested", status="cancelling", severity="warning",
                              data={"cancel_requested": True, "mode": "cooperative"})
        return self.summary(run_id)

    def _worker(self, run_id: str, cancel: threading.Event) -> None:
        from app.agent.content_scout import ContentScout
        from app.agent.react.engine import ExecutionCancelledError

        run_dir = self.settings.output_dir / run_id
        try:
            self.db.transition_run(run_id, RunStatus.RUNNING, stage="gathering")
            self._update_manifest(run_id, status="running")
            self.bus.publish_sync(run_id=run_id, event_type="run.started", status="running", agent_id="content_scout",
                                  data={"run_id": run_id})

            def cancelled() -> bool:
                return cancel.is_set() or self.db.is_cancel_requested(run_id)

            def on_event(event_type: str, data: dict[str, Any]) -> None:
                failed = event_type in ("agent.failed", "tool.execution_failed")
                warn = event_type in ("agent.final_rejected", "agent.provider_failed")
                status = "failed" if failed else "completed" if event_type.endswith(("completed", "accepted")) else "running"
                stage = stage_for(event_type, data)
                if stage:
                    self.db.update_run_fields(run_id, current_stage=stage)
                self.bus.publish_sync(run_id=run_id, event_type=event_type, agent_id="content_scout", status=status,
                                      severity="error" if failed else "warning" if warn else "info",
                                      data=redact_sensitive(data))

            result = asyncio.run(ContentScout(self.settings).scout(on_event=on_event, cancel_check=cancelled))
            _write(run_dir / RESULT, result.model_dump(mode="json"))
            self._update_manifest(run_id, status="completed", completed_at=_now(), pick_count=len(result.picks),
                                  candidates_seen=result.candidates_seen, decision_mode=result.decision_mode)
            self.db.transition_run(run_id, RunStatus.COMPLETED)
            self.bus.publish_sync(
                run_id=run_id, event_type="scout.completed", agent_id="content_scout", status="completed",
                severity="info" if result.picks else "warning",
                data={"pick_count": len(result.picks), "candidates_seen": result.candidates_seen,
                      "stop_reason": result.stop_reason, "notes": result.notes},
            )
            self.bus.publish_sync(run_id=run_id, event_type="run.completed", status="completed",
                                  data={"final_status": "completed", "pick_count": len(result.picks)})
        except ExecutionCancelledError as exc:
            self._update_manifest(run_id, status="cancelled", completed_at=_now())
            self.db.transition_run(run_id, RunStatus.CANCELLED, error=str(exc))
            self.bus.publish_sync(run_id=run_id, event_type="run.cancelled", status="cancelled", severity="warning",
                                  data={"reason": str(exc)})
        except Exception as exc:  # noqa: BLE001 - every failure is recorded on the run, never swallowed
            message = f"{type(exc).__name__}: {exc}"
            self._update_manifest(run_id, status="failed", completed_at=_now(), error=message)
            self.db.transition_run(run_id, RunStatus.FAILED, error=message)
            self.db.append_log(level="ERROR", logger="control_center.scout", message=message, run_id=run_id)
            self.bus.publish_sync(run_id=run_id, event_type="run.failed", status="failed", severity="error",
                                  data={"error": message})
        finally:
            with self._lock:
                self._active.pop(run_id, None)

    # ── Files ────────────────────────────────────────────────────────────
    def _dir(self, run_id: str) -> Path:
        row = self.db.get_run(run_id)
        if row is None or row["execution_type"] != SCOUT:
            raise ControlCenterError(404, "not_found", f"Unknown scout run '{run_id}'.")
        return Path(row["run_dir"]) if row["run_dir"] else self.settings.output_dir / run_id

    def _update_manifest(self, run_id: str, **fields: Any) -> None:
        path = self.settings.output_dir / run_id / MANIFEST
        data = _read(path) or {}
        data.update(fields)
        _write(path, data)

    # ── Queries ──────────────────────────────────────────────────────────
    def summary(self, run_id: str, row: dict[str, Any] | None = None) -> ScoutRunSummary:
        row = row or self.db.get_run(run_id)
        if row is None or row["execution_type"] != SCOUT:
            raise ControlCenterError(404, "not_found", f"Unknown scout run '{run_id}'.")
        run_dir = Path(row["run_dir"]) if row["run_dir"] else self.settings.output_dir / run_id
        manifest = _read(run_dir / MANIFEST) or {}
        return ScoutRunSummary(
            run_id=run_id, status=row["status"], created_at=row["created_at"], completed_at=row.get("completed_at"),
            duration_ms=row.get("duration_ms"), current_stage=row.get("current_stage"),
            cancel_requested=bool(row.get("cancel_requested")), error=row.get("error"),
            pick_count=manifest.get("pick_count"), candidates_seen=manifest.get("candidates_seen"),
            decision_mode=manifest.get("decision_mode"),
        )

    def list_scouts(self, *, page: int, page_size: int) -> Page[ScoutRunSummary]:
        rows, total = self.db.list_runs(execution_type=SCOUT, page=page, page_size=page_size)
        return Page(items=[self.summary(r["run_id"], r) for r in rows], total=total, page=page, page_size=page_size)

    def detail(self, run_id: str) -> ScoutRunDetail:
        run_dir = self._dir(run_id)
        raw = _read(run_dir / RESULT)
        result = ScoutResult.model_validate(raw) if isinstance(raw, dict) else None
        return ScoutRunDetail(**self.summary(run_id).model_dump(), result=result)
