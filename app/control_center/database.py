import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.control_center.contracts import (
    PERMITTED_RUN_TRANSITIONS,
    TERMINAL_RUN_STATUSES,
    RunEvent,
    RunStatus,
)
from app.control_center.security import ControlCenterError, redact_sensitive

SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ControlCenterDB:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @contextmanager
    def _session(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        existing = getattr(self._local, "conn", None)
        if existing is not None:
            if write:
                with self._write_lock:
                    yield existing
            else:
                yield existing
            return
        conn = self._connect()
        self._local.conn = conn
        try:
            if write:
                with self._write_lock:
                    yield conn
            else:
                yield conn
        finally:
            self._local.conn = None
            if conn.in_transaction:
                conn.rollback()
            conn.close()

    def _init_schema(self) -> None:
        with self._session(write=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    execution_type TEXT NOT NULL DEFAULT 'pipeline',
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    duration_ms REAL,
                    current_stage TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    run_dir TEXT,
                    has_video INTEGER NOT NULL DEFAULT 0,
                    video_id TEXT,
                    publish_status TEXT,
                    quality_approved INTEGER,
                    indexed_from_disk INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);

                CREATE TABLE IF NOT EXISTS run_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    run_id TEXT NOT NULL,
                    agent_id TEXT,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'info',
                    correlation_id TEXT,
                    provenance TEXT NOT NULL DEFAULT 'live',
                    payload_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_events_run_seq ON run_events(run_id, seq);
                CREATE INDEX IF NOT EXISTS idx_events_type ON run_events(event_type);
                CREATE INDEX IF NOT EXISTS idx_events_agent ON run_events(agent_id);

                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    video_id TEXT,
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'pending',
                    reason TEXT NOT NULL,
                    proposed_action TEXT NOT NULL,
                    requested_at TEXT NOT NULL,
                    decided_at TEXT,
                    actor_id TEXT,
                    decision TEXT,
                    explanation TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status);
                CREATE INDEX IF NOT EXISTS idx_approvals_run ON approvals(run_id);

                CREATE TABLE IF NOT EXISTS evaluations (
                    report_id TEXT PRIMARY KEY,
                    run_id TEXT,
                    video_id TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    decision_state TEXT NOT NULL,
                    publish_status TEXT NOT NULL,
                    creative_score REAL,
                    factual_score REAL,
                    technical_score REAL,
                    evaluated_dimensions INTEGER NOT NULL DEFAULT 0,
                    critical_failures INTEGER NOT NULL DEFAULT 0,
                    evaluator_model TEXT,
                    report_path TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evals_run ON evaluations(run_id);
                CREATE INDEX IF NOT EXISTS idx_evals_video ON evaluations(video_id, version);

                CREATE TABLE IF NOT EXISTS app_logs (
                    log_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    level TEXT NOT NULL,
                    logger TEXT NOT NULL,
                    message TEXT NOT NULL,
                    run_id TEXT,
                    traceback TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_logs_run ON app_logs(run_id);
                CREATE INDEX IF NOT EXISTS idx_logs_ts ON app_logs(timestamp DESC);

                CREATE TABLE IF NOT EXISTS index_meta (
                    path TEXT PRIMARY KEY,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    kind TEXT NOT NULL
                );
                """
            )
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def ping(self) -> bool:
        with self._session() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row["ok"] == 1)

    # ── Runs ──────────────────────────────────────────────────────────────
    def create_run(
        self,
        run_id: str,
        topic: str,
        execution_type: str,
        run_dir: str | None = None,
        *,
        status: RunStatus = RunStatus.CREATED,
        indexed_from_disk: bool = False,
        created_at: str | None = None,
    ) -> None:
        now = created_at or utc_now()
        with self._session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, topic, execution_type, status, created_at, run_dir, indexed_from_disk, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO NOTHING
                """,
                (run_id, topic, execution_type, status.value, now, run_dir, int(indexed_from_disk), now),
            )

    def transition_run(
        self,
        run_id: str,
        new_status: RunStatus,
        *,
        stage: str | None = None,
        error: str | None = None,
        allow_same: bool = True,
        force_recovery: bool = False,
        **fields: Any,
    ) -> dict[str, Any]:
        with self._session(write=True) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
            current = RunStatus(row["status"])
            if not (allow_same and current == new_status) and new_status not in PERMITTED_RUN_TRANSITIONS[current]:
                if force_recovery and current not in TERMINAL_RUN_STATUSES:
                    pass
                else:
                    conn.execute("ROLLBACK")
                    raise ControlCenterError(
                        409,
                        "invalid_transition",
                        f"Run '{run_id}' cannot transition from '{current.value}' to '{new_status.value}'.",
                    )

            now = utc_now()
            updates: dict[str, Any] = {"status": new_status.value, "updated_at": now}
            if stage is not None:
                updates["current_stage"] = stage
            elif new_status in TERMINAL_RUN_STATUSES or new_status == RunStatus.WAITING_FOR_APPROVAL:
                updates["current_stage"] = new_status.value
            if error is not None:
                updates["error"] = error
            if new_status == RunStatus.RUNNING and row["started_at"] is None:
                updates["started_at"] = now
            if new_status in TERMINAL_RUN_STATUSES or new_status == RunStatus.WAITING_FOR_APPROVAL:
                if row["completed_at"] is None or new_status in TERMINAL_RUN_STATUSES:
                    updates["completed_at"] = now
                started = row["started_at"]
                if started:
                    try:
                        updates["duration_ms"] = max(
                            0.0,
                            (datetime.fromisoformat(now) - datetime.fromisoformat(started)).total_seconds() * 1000.0,
                        )
                    except ValueError:
                        pass
            for key, value in fields.items():
                if key in {
                    "topic", "run_dir", "has_video", "video_id", "publish_status",
                    "quality_approved", "cancel_requested", "current_stage", "execution_type",
                }:
                    updates[key] = int(value) if isinstance(value, bool) else value

            assignments = ", ".join(f"{col}=?" for col in updates)
            conn.execute(f"UPDATE runs SET {assignments} WHERE run_id=?", (*updates.values(), run_id))
            conn.execute("COMMIT")
            return dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())

    def update_run_fields(self, run_id: str, **fields: Any) -> None:
        allowed = {
            "topic", "current_stage", "cancel_requested", "error", "run_dir",
            "has_video", "video_id", "publish_status", "quality_approved", "execution_type",
        }
        updates = {k: (int(v) if isinstance(v, bool) else v) for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = utc_now()
        assignments = ", ".join(f"{col}=?" for col in updates)
        with self._session(write=True) as conn:
            conn.execute(f"UPDATE runs SET {assignments} WHERE run_id=?", (*updates.values(), run_id))

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return dict(row) if row else None

    def request_cancel(self, run_id: str) -> dict[str, Any]:
        with self._session(write=True) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise ControlCenterError(404, "not_found", f"Unknown run '{run_id}'.")
            status = RunStatus(row["status"])
            if status in TERMINAL_RUN_STATUSES or status == RunStatus.WAITING_FOR_APPROVAL:
                conn.execute("ROLLBACK")
                raise ControlCenterError(409, "invalid_transition", f"Run '{run_id}' is already in terminal state '{status.value}'.")
            if status == RunStatus.CANCELLING:
                conn.execute("ROLLBACK")
                return dict(row)
            if status not in (RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.CREATED):
                conn.execute("ROLLBACK")
                raise ControlCenterError(409, "invalid_transition", f"Run '{run_id}' in state '{status.value}' cannot be cancelled.")
            now = utc_now()
            conn.execute(
                "UPDATE runs SET cancel_requested=1, status=?, updated_at=? WHERE run_id=?",
                (RunStatus.CANCELLING.value, now, run_id),
            )
            conn.execute("COMMIT")
            return dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())

    def is_cancel_requested(self, run_id: str) -> bool:
        with self._session() as conn:
            row = conn.execute("SELECT cancel_requested FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return bool(row and row["cancel_requested"])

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
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if search:
            clauses.append("(run_id LIKE ? OR topic LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like])
        if status:
            clauses.append("status=?")
            params.append(status.value)
        if execution_type:
            clauses.append("execution_type=?")
            params.append(execution_type)
        if date_from:
            clauses.append("created_at >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("created_at <= ?")
            params.append(date_to)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        column = sort_by if sort_by in {"created_at", "completed_at", "duration_ms", "topic", "status"} else "created_at"
        direction = "ASC" if sort_order.lower() == "asc" else "DESC"
        page = max(1, page)
        page_size = max(1, min(200, page_size))
        offset = (page - 1) * page_size
        with self._session() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) AS c FROM runs {where}", params).fetchone()["c"])
            rows = conn.execute(
                f"SELECT * FROM runs {where} ORDER BY {column} {direction}, run_id DESC LIMIT ? OFFSET ?",
                (*params, page_size, offset),
            ).fetchall()
            return [dict(r) for r in rows], total

    def run_stats(self) -> dict[str, Any]:
        with self._session() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS c FROM runs GROUP BY status").fetchall()
            by_status = {r["status"]: int(r["c"]) for r in rows}
            avg_row = conn.execute(
                "SELECT AVG(duration_ms) AS avg_ms FROM runs WHERE duration_ms IS NOT NULL AND status IN ('completed','waiting_for_approval','blocked')"
            ).fetchone()
            videos = conn.execute("SELECT COUNT(*) AS c FROM runs WHERE has_video=1").fetchone()["c"]
            evals = conn.execute("SELECT COUNT(*) AS c FROM evaluations").fetchone()["c"]
            pending = conn.execute("SELECT COUNT(*) AS c FROM approvals WHERE status='pending'").fetchone()["c"]
        total = sum(by_status.values())
        successful = by_status.get("completed", 0) + by_status.get("waiting_for_approval", 0)
        return {
            "total_runs": total,
            "successful_runs": successful,
            "failed_runs": by_status.get("failed", 0),
            "cancelled_runs": by_status.get("cancelled", 0),
            "blocked_runs": by_status.get("blocked", 0),
            "active_runs": sum(by_status.get(s, 0) for s in ("created", "queued", "running", "cancelling")),
            "pending_approvals": int(pending),
            "average_duration_ms": round(float(avg_row["avg_ms"]), 1) if avg_row and avg_row["avg_ms"] is not None else None,
            "videos_produced": int(videos),
            "evaluation_reports": int(evals),
            "by_status": by_status,
        }

    def recover_interrupted_runs(self) -> list[str]:
        now = utc_now()
        with self._session(write=True) as conn:
            rows = conn.execute(
                "SELECT run_id, status FROM runs WHERE status IN ('created','queued','running','cancelling')"
            ).fetchall()
            ids = [r["run_id"] for r in rows]
            for run_id in ids:
                conn.execute(
                    """
                    UPDATE runs SET status=?, error=?, completed_at=?, updated_at=?
                    WHERE run_id=?
                    """,
                    (RunStatus.FAILED.value, "interrupted_by_restart: server process restarted while run was active", now, now, run_id),
                )
        return ids

    # ── Events ────────────────────────────────────────────────────────────
    def append_event(
        self,
        *,
        run_id: str,
        event_type: str,
        agent_id: str | None = None,
        status: str = "info",
        severity: str = "info",
        data: dict[str, Any] | None = None,
        correlation_id: str | None = None,
        provenance: str = "live",
        event_id: str | None = None,
        timestamp: str | None = None,
    ) -> RunEvent:
        eid = event_id or f"evt_{uuid.uuid4().hex[:20]}"
        ts = timestamp or utc_now()
        payload = json.dumps(redact_sensitive(data or {}), ensure_ascii=False, default=str)
        with self._session(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO run_events (event_id, run_id, agent_id, event_type, timestamp, status, severity, correlation_id, provenance, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, run_id, agent_id, event_type, ts, status, severity, correlation_id, provenance, payload),
            )
            seq = int(cur.lastrowid)
        return RunEvent(
            seq=seq,
            event_id=eid,
            run_id=run_id,
            agent_id=agent_id,
            event_type=event_type,
            timestamp=ts,
            status=status,
            severity=severity,
            correlation_id=correlation_id,
            provenance=provenance,
            data=json.loads(payload),
        )

    def list_events(
        self,
        run_id: str,
        *,
        after_seq: int = 0,
        event_type: str | None = None,
        limit: int = 500,
    ) -> list[RunEvent]:
        clauses = ["run_id=?", "seq>?"]
        params: list[Any] = [run_id, max(0, after_seq)]
        if event_type:
            clauses.append("event_type=?")
            params.append(event_type)
        limit = max(1, min(2000, limit))
        with self._session() as conn:
            rows = conn.execute(
                f"SELECT * FROM run_events WHERE {' AND '.join(clauses)} ORDER BY seq ASC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def recent_events(self, *, limit: int = 30, severity: str | None = None, agent_id: str | None = None) -> list[RunEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("severity=?")
            params.append(severity)
        if agent_id:
            clauses.append("agent_id=?")
            params.append(agent_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._session() as conn:
            rows = conn.execute(
                f"SELECT * FROM run_events {where} ORDER BY seq DESC LIMIT ?",
                (*params, max(1, min(200, limit))),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def count_events_after(self, after_seq: int, run_id: str | None = None) -> list[RunEvent]:
        with self._session() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM run_events WHERE seq>? AND run_id=? ORDER BY seq ASC LIMIT 500",
                    (after_seq, run_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM run_events WHERE seq>? ORDER BY seq ASC LIMIT 500",
                    (after_seq,),
                ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def max_event_seq(self) -> int:
        with self._session() as conn:
            return int(conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM run_events").fetchone()["m"])

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> RunEvent:
        try:
            data = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError):
            data = {}
        return RunEvent(
            seq=int(row["seq"]),
            event_id=row["event_id"],
            run_id=row["run_id"],
            agent_id=row["agent_id"],
            event_type=row["event_type"],
            timestamp=row["timestamp"],
            status=row["status"],
            severity=row["severity"],
            correlation_id=row["correlation_id"],
            provenance=row["provenance"],
            data=data,
        )

    def agent_event_stats(self) -> dict[str, dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT agent_id,
                       COUNT(*) AS events,
                       SUM(CASE WHEN event_type='agent.started' THEN 1 ELSE 0 END) AS starts,
                       SUM(CASE WHEN event_type='agent.failed' OR severity IN ('error','critical') THEN 1 ELSE 0 END) AS failures,
                       MAX(timestamp) AS last_at
                FROM run_events
                WHERE agent_id IS NOT NULL
                GROUP BY agent_id
                """
            ).fetchall()
            active = conn.execute(
                "SELECT DISTINCT current_stage FROM runs WHERE status IN ('running','cancelling')"
            ).fetchall()
        stages = {r["current_stage"] for r in active if r["current_stage"]}
        result: dict[str, dict[str, Any]] = {}
        for r in rows:
            aid = r["agent_id"]
            result[aid] = {
                "events": int(r["events"] or 0),
                "executions": int(r["starts"] or 0),
                "failures": int(r["failures"] or 0),
                "last_execution_at": r["last_at"],
                "active": aid in stages,
            }
        return result

    def tool_event_stats(self) -> dict[str, dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT json_extract(payload_json, '$.tool_name') AS tool_name,
                       event_type,
                       COUNT(*) AS c,
                       MAX(timestamp) AS last_at
                FROM run_events
                WHERE event_type IN ('tool.execution_completed','tool.execution_failed')
                  AND json_extract(payload_json, '$.tool_name') IS NOT NULL
                GROUP BY tool_name, event_type
                """
            ).fetchall()
        stats: dict[str, dict[str, Any]] = {}
        for r in rows:
            name = r["tool_name"]
            entry = stats.setdefault(name, {"total_calls": 0, "successful_calls": 0, "failed_calls": 0, "last_executed_at": None})
            entry["total_calls"] += int(r["c"])
            if r["event_type"] == "tool.execution_completed":
                entry["successful_calls"] += int(r["c"])
            else:
                entry["failed_calls"] += int(r["c"])
            if not entry["last_executed_at"] or (r["last_at"] and r["last_at"] > entry["last_executed_at"]):
                entry["last_executed_at"] = r["last_at"]
        return stats

    # ── Approvals ─────────────────────────────────────────────────────────
    def create_approval(
        self,
        *,
        approval_id: str,
        run_id: str,
        video_id: str | None,
        version: int,
        reason: str,
        proposed_action: str,
        requested_at: str | None = None,
    ) -> dict[str, Any]:
        ts = requested_at or utc_now()
        with self._session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO approvals (approval_id, run_id, video_id, version, status, reason, proposed_action, requested_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)
                ON CONFLICT(approval_id) DO NOTHING
                """,
                (approval_id, run_id, video_id, version, reason, proposed_action, ts),
            )
            row = conn.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            return dict(row)

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            return dict(row) if row else None

    def list_approvals(
        self,
        *,
        status: str | None = None,
        run_id: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status=?")
            params.append(status)
        if run_id:
            clauses.append("run_id=?")
            params.append(run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        page = max(1, page)
        page_size = max(1, min(200, page_size))
        with self._session() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) AS c FROM approvals {where}", params).fetchone()["c"])
            rows = conn.execute(
                f"SELECT * FROM approvals {where} ORDER BY requested_at DESC LIMIT ? OFFSET ?",
                (*params, page_size, (page - 1) * page_size),
            ).fetchall()
            return [dict(r) for r in rows], total

    def decide_approval(
        self,
        approval_id: str,
        *,
        status: str,
        decision: str,
        actor_id: str,
        explanation: str,
    ) -> dict[str, Any]:
        with self._session(write=True) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise ControlCenterError(404, "not_found", f"Unknown approval '{approval_id}'.")
            if row["status"] != "pending":
                conn.execute("ROLLBACK")
                raise ControlCenterError(409, "already_decided", f"Approval '{approval_id}' was already decided ({row['status']}).")
            now = utc_now()
            conn.execute(
                """
                UPDATE approvals SET status=?, decided_at=?, actor_id=?, decision=?, explanation=?
                WHERE approval_id=?
                """,
                (status, now, actor_id, decision, explanation, approval_id),
            )
            conn.execute("COMMIT")
            return dict(conn.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone())

    # ── Evaluations ───────────────────────────────────────────────────────
    def upsert_evaluation(
        self,
        *,
        report_id: str,
        run_id: str | None,
        video_id: str,
        version: int,
        created_at: str,
        decision_state: str,
        publish_status: str,
        creative_score: float | None,
        factual_score: float | None,
        technical_score: float | None,
        evaluated_dimensions: int,
        critical_failures: int,
        evaluator_model: str | None,
        report_path: str,
    ) -> None:
        with self._session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO evaluations (
                    report_id, run_id, video_id, version, created_at, decision_state, publish_status,
                    creative_score, factual_score, technical_score, evaluated_dimensions,
                    critical_failures, evaluator_model, report_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(report_id) DO UPDATE SET
                    run_id=excluded.run_id,
                    decision_state=excluded.decision_state,
                    publish_status=excluded.publish_status,
                    creative_score=excluded.creative_score,
                    factual_score=excluded.factual_score,
                    technical_score=excluded.technical_score,
                    evaluated_dimensions=excluded.evaluated_dimensions,
                    critical_failures=excluded.critical_failures,
                    evaluator_model=excluded.evaluator_model,
                    report_path=excluded.report_path
                """,
                (
                    report_id, run_id, video_id, version, created_at, decision_state, publish_status,
                    creative_score, factual_score, technical_score, evaluated_dimensions,
                    critical_failures, evaluator_model, report_path,
                ),
            )

    def list_evaluations(
        self,
        *,
        run_id: str | None = None,
        video_id: str | None = None,
        decision_state: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id=?")
            params.append(run_id)
        if video_id:
            clauses.append("video_id=?")
            params.append(video_id)
        if decision_state:
            clauses.append("decision_state=?")
            params.append(decision_state)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        page = max(1, page)
        page_size = max(1, min(200, page_size))
        with self._session() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) AS c FROM evaluations {where}", params).fetchone()["c"])
            rows = conn.execute(
                f"SELECT * FROM evaluations {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (*params, page_size, (page - 1) * page_size),
            ).fetchall()
            return [dict(r) for r in rows], total

    def get_evaluation(self, report_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM evaluations WHERE report_id=?", (report_id,)).fetchone()
            return dict(row) if row else None

    # ── Logs & Index Metadata ─────────────────────────────────────────────
    def append_log(
        self,
        *,
        level: str,
        logger: str,
        message: str,
        run_id: str | None = None,
        traceback: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        clean_msg = redact_sensitive(message, max_string=2000)
        clean_tb = redact_sensitive(traceback, max_string=8000) if traceback else None
        with self._session(write=True) as conn:
            conn.execute(
                "INSERT INTO app_logs (log_id, timestamp, level, logger, message, run_id, traceback) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (f"log_{uuid.uuid4().hex[:16]}", timestamp or utc_now(), level, logger, clean_msg, run_id, clean_tb),
            )

    def list_logs(
        self,
        *,
        run_id: str | None = None,
        level: str | None = None,
        search: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id=?")
            params.append(run_id)
        if level:
            clauses.append("level=?")
            params.append(level)
        if search:
            clauses.append("(message LIKE ? OR logger LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%"])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        page = max(1, page)
        page_size = max(1, min(200, page_size))
        with self._session() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) AS c FROM app_logs {where}", params).fetchone()["c"])
            rows = conn.execute(
                f"SELECT * FROM app_logs {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (*params, page_size, (page - 1) * page_size),
            ).fetchall()
            return [dict(r) for r in rows], total

    def recent_error_count(self, *, limit: int = 100) -> int:
        with self._session() as conn:
            return int(
                conn.execute("SELECT COUNT(*) AS c FROM app_logs WHERE level IN ('ERROR','CRITICAL')").fetchone()["c"]
            )

    def get_index_meta(self, path: str) -> tuple[int, int, str] | None:
        with self._session() as conn:
            row = conn.execute("SELECT mtime_ns, size, kind FROM index_meta WHERE path=?", (path,)).fetchone()
            return (int(row["mtime_ns"]), int(row["size"]), row["kind"]) if row else None

    def set_index_meta(self, path: str, mtime_ns: int, size: int, kind: str) -> None:
        with self._session(write=True) as conn:
            conn.execute(
                "INSERT INTO index_meta (path, mtime_ns, size, kind) VALUES (?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET mtime_ns=excluded.mtime_ns, size=excluded.size, kind=excluded.kind",
                (path, mtime_ns, size, kind),
            )
