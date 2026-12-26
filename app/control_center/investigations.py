"""Research Studio: research-only investigations on top of the existing run, event and SSE machinery.

An investigation is a run with ``execution_type="investigation"`` that executes only the ResearchAgent. Its files live
in ``output/<run_id>/`` like every other run: ``investigation.json`` (request, lineage, outcome), ``research_brief.json``,
``discovery_report.json`` and ``react_trace.json``. Nothing here computes research itself; it reads what the agent
recorded and derives states with ``app.agent.discovery.outcome``. Values that were never measured are ``None`` and
reported as ``not_evaluated``.
"""

import asyncio
import json
import re
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from app.agent.discovery.models import DiscoveryReport
from app.agent.discovery.outcome import PENDING_STATES, research_outcome
from app.agent.llm import LLMClient
from app.config import Settings
from app.control_center.contracts import Page, RunStatus, StrictModel
from app.control_center.database import ControlCenterDB
from app.control_center.events import EventBus
from app.control_center.security import ControlCenterError, redact_sensitive

INVESTIGATION = "investigation"
MANIFEST = "investigation.json"


# ── Contracts ─────────────────────────────────────────────────────────────
class FollowUpKind(str, Enum):
    COUNTER_EVIDENCE = "counter_evidence"
    INDEPENDENT_CONFIRMATION = "independent_confirmation"
    CONTRADICTION = "contradiction"
    OPEN_QUESTIONS = "open_questions"
    CUSTOM = "custom"


class InvestigationCreateRequest(StrictModel):
    subject: str = Field(min_length=5, max_length=400)
    objectives: str | None = Field(default=None, max_length=1000)
    # The ReAct tool-call budget: the only depth setting the ResearchAgent supports.
    max_react_iterations: int = Field(default=8, ge=2, le=10)


class ChallengeKind(str, Enum):
    # Answered from what the run recorded; no new research.
    WHY_TRUST_SOURCE = "why_trust_source"
    UNANSWERED_QUESTIONS = "unanswered_questions"
    WHAT_WOULD_CHANGE = "what_would_change"
    METHODOLOGY = "methodology"
    # Start a linked follow-up investigation; the original is never changed.
    FIND_COUNTER_EVIDENCE = "find_counter_evidence"
    FIND_INDEPENDENT_CONFIRMATION = "find_independent_confirmation"
    INVESTIGATE_CONTRADICTION = "investigate_contradiction"
    INVESTIGATE_OPEN_QUESTIONS = "investigate_open_questions"
    CUSTOM_QUESTION = "custom_question"


class ChallengeRequest(StrictModel):
    kind: ChallengeKind
    # A reference ID or claim label the challenge is about, where the kind needs one.
    target: str | None = Field(default=None, max_length=300)
    question: str | None = Field(default=None, min_length=5, max_length=400)
    max_react_iterations: int = Field(default=6, ge=2, le=10)


class InvestigationSummary(StrictModel):
    run_id: str
    subject: str
    objectives: str | None = None
    status: str
    research_state: str | None = None
    created_at: str
    completed_at: str | None = None
    duration_ms: float | None = None
    current_stage: str | None = None
    cancel_requested: bool = False
    error: str | None = None
    source_count: int | None = None
    claim_count: int | None = None
    open_question_count: int | None = None
    confidence: float | None = None
    parent_run_id: str | None = None
    follow_up_kind: str | None = None


class InvestigationDetail(InvestigationSummary):
    max_react_iterations: int | None = None
    stop_reason: str | None = None
    state_reasons: list[str] = Field(default_factory=list)
    questions: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    claims: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    completion: dict[str, Any] | None = None
    searches: list[dict[str, Any]] = Field(default_factory=list)
    brief: dict[str, Any] | None = None
    evidence_graph: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = Field(default_factory=list)
    children: list[InvestigationSummary] = Field(default_factory=list)
    # True when the run predates the Studio and its report has no per-claim records.
    legacy_report: bool = False
    plan: dict[str, Any] | None = None
    synthesis: dict[str, Any] | None = None
    audit: dict[str, Any] | None = None
    stop_cause: str | None = None


class Metric(StrictModel):
    key: str
    label: str
    group: Literal["research_quality", "execution"]
    state: Literal["evaluated", "not_evaluated"]
    value: float | None = None
    display: str
    higher_is_better: bool | None = True
    detail: str


class ChallengeResponse(StrictModel):
    mode: Literal["answer", "investigation"]
    kind: ChallengeKind
    answer: dict[str, Any] | None = None
    investigation: InvestigationSummary | None = None


# ── Service ───────────────────────────────────────────────────────────────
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


class InvestigationService:
    def __init__(self, db: ControlCenterDB, bus: EventBus, settings: Settings) -> None:
        self.db = db
        self.bus = bus
        self.settings = settings
        self._lock = threading.RLock()
        self._active: dict[str, threading.Event] = {}

    # ── Start ────────────────────────────────────────────────────────────
    def _allocate(self, subject: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")[:34] or "research"
        base = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-investigation-{slug}"
        candidate, n = base, 1
        while self.db.get_run(candidate) is not None or (self.settings.output_dir / candidate).exists():
            candidate, n = f"{base}-{n}", n + 1
        return candidate

    def start(
        self, request: InvestigationCreateRequest, *, parent_run_id: str | None = None, follow_up_kind: str | None = None,
        focus: dict[str, Any] | None = None,
    ) -> InvestigationSummary:
        subject = " ".join(request.subject.split())
        with self._lock:
            # A double click must not start the same investigation twice.
            for run_id in self._active:
                manifest = self._manifest(run_id) or {}
                if manifest.get("subject") == subject and manifest.get("objectives") == request.objectives:
                    raise ControlCenterError(409, "duplicate_investigation", f"An identical investigation is running: {run_id}.")
            run_id = self._allocate(subject)
            run_dir = self.settings.output_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            _write(run_dir / MANIFEST, {
                "run_id": run_id, "subject": subject, "objectives": request.objectives,
                "max_react_iterations": request.max_react_iterations, "parent_run_id": parent_run_id,
                "follow_up_kind": follow_up_kind, "focus": focus, "created_at": _now(), "status": "queued",
            })
            self.db.create_run(run_id, subject, INVESTIGATION, str(run_dir.resolve()), status=RunStatus.CREATED)
            self.db.transition_run(run_id, RunStatus.QUEUED)
            cancel = threading.Event()
            self._active[run_id] = cancel
        self.bus.publish_sync(
            run_id=run_id, event_type="run.created", status="queued", agent_id="research_agent",
            data={"execution_type": INVESTIGATION, "subject": subject, "objectives": request.objectives,
                  "max_react_iterations": request.max_react_iterations, "parent_run_id": parent_run_id,
                  "follow_up_kind": follow_up_kind},
        )
        threading.Thread(target=self._worker, args=(run_id, cancel), name=f"agentos-inv-{run_id[:20]}", daemon=True).start()
        return self.summary(run_id)

    def cancel(self, run_id: str) -> InvestigationSummary:
        self._dir(run_id)
        row = self.db.get_run(run_id)
        if row["status"] in ("completed", "failed", "cancelled", "blocked"):
            raise ControlCenterError(409, "already_finished", f"Investigation is {row['status']}.")
        self.db.request_cancel(run_id)
        with self._lock:
            flag = self._active.get(run_id)
        if flag is not None:
            flag.set()
        self.bus.publish_sync(run_id=run_id, event_type="run.cancel_requested", status="cancelling", severity="warning",
                              data={"cancel_requested": True, "mode": "cooperative"})
        return self.summary(run_id)

    def _worker(self, run_id: str, cancel: threading.Event) -> None:
        from app.agent.react.engine import ExecutionCancelledError
        from app.agent.research_agent import ResearchAgent

        run_dir = self.settings.output_dir / run_id
        manifest = self._manifest(run_id) or {}
        try:
            self.db.transition_run(run_id, RunStatus.RUNNING, stage="research")
            self.bus.publish_sync(run_id=run_id, event_type="run.started", status="running", agent_id="research_agent",
                                  data={"run_id": run_id})

            def cancelled() -> bool:
                return cancel.is_set() or self.db.is_cancel_requested(run_id)

            def on_event(event_type: str, data: dict[str, Any]) -> None:
                failed = event_type in ("agent.failed", "tool.execution_failed")
                warn = event_type in ("agent.final_rejected", "agent.provider_failed") or (
                    event_type == "agent.final_accepted" and data.get("open_gaps"))
                status = "failed" if failed else "completed" if event_type.endswith(("completed", "extracted")) else "running"
                stage = _stage_for(event_type, data)
                if stage:
                    self.db.update_run_fields(run_id, current_stage=stage)
                self.bus.publish_sync(
                    run_id=run_id, event_type=event_type, agent_id="research_agent", status=status,
                    severity="error" if failed else "warning" if warn else "info", data=redact_sensitive(data),
                )

            agent = ResearchAgent(self.settings)
            result = asyncio.run(agent.run(
                manifest["subject"], max_iterations=int(manifest.get("max_react_iterations") or 8),
                on_event=on_event, cancel_check=cancelled, objectives=manifest.get("objectives"),
            ))
            _write(run_dir / "research_brief.json", result.brief.model_dump(mode="json"))
            _write(run_dir / "react_trace.json", result.trace)
            outcome = None
            if result.discovery is not None:
                _write(run_dir / "discovery_report.json", result.discovery)
                outcome = research_outcome(DiscoveryReport.model_validate(result.discovery), result.stop_reason)
            state = outcome.state if outcome else "partially_complete"
            reasons = outcome.reasons if outcome else ["Single-source research: no completion criteria were evaluated."]
            provider_error = (result.discovery or {}).get("provider_error")
            # What actually answered the model calls (per call in discovery_report.json), not what was configured.
            provider_usage = (result.provider_usage or {}).get("summary")
            if provider_error:
                # Partial work is kept, and the run says plainly that the model provider stopped it.
                reasons = [*reasons, f"provider: {provider_error.get('provider')} {provider_error.get('model')} "
                                     f"{provider_error.get('category')} (HTTP {provider_error.get('status')}): "
                                     f"{provider_error.get('message')}"]
            self._update_manifest(run_id, status="completed", completed_at=_now(), stop_reason=result.stop_reason,
                                  iterations=result.iterations, research_state=state, state_reasons=reasons,
                                  stop_cause=outcome.stop_cause if outcome else None,
                                  audit_status=outcome.audit_status if outcome else None,
                                  provider_error=provider_error, provider_usage=provider_usage)
            self.db.transition_run(run_id, RunStatus.COMPLETED)
            self.bus.publish_sync(
                run_id=run_id, event_type="research.final_state", agent_id="research_agent", status="completed",
                severity="info" if state == "complete" else "warning",
                data={"research_state": state, "reasons": reasons, "stop_reason": result.stop_reason,
                      "stop_cause": outcome.stop_cause if outcome else None,
                      "audit_status": outcome.audit_status if outcome else None,
                      "open_questions": outcome.open_questions if outcome else [],
                      "provider_error": provider_error,
                      "provider_usage": provider_usage,
                      "confidence": result.brief.confidence},
            )
            self.bus.publish_sync(run_id=run_id, event_type="run.completed", status="completed",
                                  data={"final_status": "completed", "research_state": state})
        except ExecutionCancelledError as exc:
            self._update_manifest(run_id, status="cancelled", completed_at=_now(), research_state=None)
            self.db.transition_run(run_id, RunStatus.CANCELLED, error=str(exc))
            self.bus.publish_sync(run_id=run_id, event_type="run.cancelled", status="cancelled", severity="warning",
                                  data={"reason": str(exc)})
        except Exception as exc:  # noqa: BLE001 - every failure is recorded on the run, never swallowed
            message = f"{type(exc).__name__}: {exc}"
            self._update_manifest(run_id, status="failed", completed_at=_now(), research_state="failed", error=message)
            self.db.transition_run(run_id, RunStatus.FAILED, error=message)
            self.db.append_log(level="ERROR", logger="control_center.investigation", message=message, run_id=run_id)
            self.bus.publish_sync(run_id=run_id, event_type="run.failed", status="failed", severity="error",
                                  data={"error": message, "research_state": "failed"})
        finally:
            with self._lock:
                self._active.pop(run_id, None)

    # ── Files ────────────────────────────────────────────────────────────
    def _dir(self, run_id: str) -> Path:
        row = self.db.get_run(run_id)
        if row is None or row["execution_type"] != INVESTIGATION:
            raise ControlCenterError(404, "not_found", f"Unknown investigation '{run_id}'.")
        return Path(row["run_dir"]) if row["run_dir"] else self.settings.output_dir / run_id

    def _manifest(self, run_id: str) -> dict[str, Any] | None:
        data = _read(self.settings.output_dir / run_id / MANIFEST)
        return data if isinstance(data, dict) else None

    def _update_manifest(self, run_id: str, **fields: Any) -> None:
        path = self.settings.output_dir / run_id / MANIFEST
        data = _read(path) or {}
        data.update(fields)
        _write(path, data)

    def _report(self, run_dir: Path) -> DiscoveryReport | None:
        raw = _read(run_dir / "discovery_report.json")
        if not isinstance(raw, dict):
            return None
        try:
            return DiscoveryReport.model_validate(raw)
        except ValidationError:
            return None

    # ── Queries ──────────────────────────────────────────────────────────
    def summary(self, run_id: str, row: dict[str, Any] | None = None) -> InvestigationSummary:
        row = row or self.db.get_run(run_id)
        if row is None:
            raise ControlCenterError(404, "not_found", f"Unknown investigation '{run_id}'.")
        run_dir = Path(row["run_dir"]) if row["run_dir"] else self.settings.output_dir / run_id
        manifest = _read(run_dir / MANIFEST) or {}
        brief = _read(run_dir / "research_brief.json") or {}
        report = self._report(run_dir)
        open_count = None
        if report is not None:
            open_count = len(research_outcome(report, manifest.get("stop_reason")).open_questions)
        return InvestigationSummary(
            run_id=run_id, subject=manifest.get("subject") or row["topic"], objectives=manifest.get("objectives"),
            status=row["status"], research_state=manifest.get("research_state"), created_at=row["created_at"],
            completed_at=row.get("completed_at"), duration_ms=row.get("duration_ms"), current_stage=row.get("current_stage"),
            cancel_requested=bool(row.get("cancel_requested")), error=row.get("error"),
            source_count=len(report.sources) if report and report.sources else (len(brief["sources"]) if brief.get("sources") else None),
            claim_count=len(report.claims) if report and report.claims else (len(brief["verified_claims"]) if brief.get("verified_claims") else None),
            open_question_count=open_count, confidence=brief.get("confidence"),
            parent_run_id=manifest.get("parent_run_id"), follow_up_kind=manifest.get("follow_up_kind"),
        )

    def list_investigations(self, *, search: str | None, page: int, page_size: int) -> Page[InvestigationSummary]:
        rows, total = self.db.list_runs(search=search, execution_type=INVESTIGATION, page=page, page_size=page_size)
        return Page(items=[self.summary(r["run_id"], r) for r in rows], total=total, page=page, page_size=page_size)

    def detail(self, run_id: str) -> InvestigationDetail:
        run_dir = self._dir(run_id)
        base = self.summary(run_id)
        manifest = _read(run_dir / MANIFEST) or {}
        brief = _read(run_dir / "research_brief.json")
        report = self._report(run_dir)
        outcome = research_outcome(report, manifest.get("stop_reason")) if report else None
        rows, _ = self.db.list_runs(execution_type=INVESTIGATION, page=1, page_size=200)
        children = [
            self.summary(r["run_id"], r) for r in rows
            if (_read(Path(r["run_dir"] or "") / MANIFEST) or {}).get("parent_run_id") == run_id
        ] if rows else []
        return InvestigationDetail(
            **base.model_dump(),
            max_react_iterations=manifest.get("max_react_iterations"), stop_reason=manifest.get("stop_reason"),
            state_reasons=manifest.get("state_reasons") or (outcome.reasons if outcome else []),
            questions=[q.model_dump() for q in outcome.questions] if outcome else [],
            sources=[s.model_dump(mode="json") for s in report.sources] if report else [],
            claims=[c.model_dump() for c in report.claims] if report else [],
            relations=[r.model_dump() for r in report.relations] if report else [],
            completion=report.completion.model_dump() if report else None,
            searches=[s.model_dump() for s in report.searches] if report else [],
            brief=brief if isinstance(brief, dict) else None,
            evidence_graph=(brief or {}).get("evidence_graph") if isinstance(brief, dict) else None,
            trace=_read(run_dir / "react_trace.json") or [],
            children=children,
            legacy_report=bool(report and not report.claims and (brief or {}).get("verified_claims")),
            plan=report.plan.model_dump() if report and report.plan else None,
            synthesis=report.synthesis if report else None,
            audit=report.audit if report else None,
            stop_cause=outcome.stop_cause if outcome and outcome.stop_cause != "unknown" else manifest.get("stop_cause"),
        )

    # ── Report ───────────────────────────────────────────────────────────
    def report(self, run_id: str) -> dict[str, Any]:
        """The research report, in this order: question, status, direct answer, synthesis, questions, findings,
        evidence, confirmations, contradictions, limitations, open questions, methodology, bibliography, audit."""
        d = self.detail(run_id)
        if d.brief is None:
            raise ControlCenterError(409, "no_report", f"Investigation '{run_id}' has not produced research yet (status: {d.status}).")
        sources = {s["reference_id"]: s for s in d.sources}
        claims = d.claims
        topic_claims = [c for c in claims if 0 in c["answers"]]

        def entry(c: dict[str, Any]) -> dict[str, Any]:
            src = sources.get(c["reference_id"], {})
            category = "verified_finding" if c["verification"] == "independently_corroborated" else "reported_finding"
            if c["kind"] == "background":
                category = "background_statement"
            return {
                "label": c["label"], "claim": c["claim"], "category": category, "verification": c["verification"],
                "passage": c["passage"], "passage_verbatim": c["passage_verbatim"], "passage_location": c["passage_location"],
                "source": {"reference_id": c["reference_id"], "title": src.get("title"), "url": src.get("url"),
                           "kind": src.get("kind"), "published": src.get("published"), "access": src.get("access")},
                "answers": c["answers"], "supporting": c.get("supporting", []), "opposing": c.get("opposing", []),
            }

        relations = [r for r in d.relations if r["counted"]]
        claim_text = {c["label"]: c["claim"] for c in claims}
        brief = d.brief
        cited = {c["reference_id"] for c in claims}
        syn = d.synthesis
        read = [x for x in d.sources if x["read_status"] == "extracted"]
        searches = [x for x in d.searches if x["status"] != "redundant"]
        from app.agent.discovery.outcome import STOP_CAUSE_TEXT

        def pair(r: dict[str, Any]) -> dict[str, Any]:
            return {"a": r["a"], "b": r["b"], "point": r["point"], "a_text": claim_text.get(r["a"]), "b_text": claim_text.get(r["b"])}

        return {
            "run_id": run_id,
            "research_question": d.subject,
            "objectives": d.objectives,
            "final_status": {
                "research_state": d.research_state, "run_status": d.status, "reasons": d.state_reasons,
                "stop_reason": d.stop_reason, "stop_cause": d.stop_cause,
                "stop_cause_text": STOP_CAUSE_TEXT.get(d.stop_cause or "", None),
            },
            "direct_answer": {
                "sentences": syn["direct_answer"] if syn else [],
                "written_by": syn["written_by"] if syn else None,
                "note": (
                    "Each sentence cites the claims it rests on and was checked against them by rule."
                    if syn else "This run was saved before synthesis existed; no direct answer was written."
                ),
            },
            "executive_synthesis": {
                "questions": syn["questions"] if syn else [],
                "agreements": syn["agreements"] if syn else [],
                "disagreements": syn["disagreements"] if syn else [],
                "rejected": syn["rejected"] if syn else [],
            },
            # Kept for older clients and older runs: the primary source's abstract, labelled as a quotation.
            "executive_summary": {
                "text": brief.get("summary"),
                "provenance": "Abstract of the primary source, quoted; not a synthesis.",
                "source_url": ((brief.get("sources") or [{}])[0]).get("url"),
            },
            "questions": d.questions,
            "main_findings": [entry(c) for c in topic_claims],
            "other_findings": [entry(c) for c in claims if 0 not in c["answers"] and c["answers"]],
            "supporting_evidence": [pair(r) for r in relations if r["relation"] == "supports"],
            "independent_confirmations": [pair(r) for r in relations if r["relation"] == "supports"],
            "contradictory_evidence": [pair(r) for r in relations if r["relation"] == "contradicts"],
            "contradiction_check": "judged by meaning" if (d.completion or {}).get("judged_by") == "model"
            else "estimated from wording only",
            "limitations": [
                {"text": lim, "reference_id": x["reference_id"], "title": x["title"]}
                for x in d.sources for lim in x.get("limitations", [])
            ] or [{"text": t, "reference_id": None, "title": None} for t in brief.get("limitations") or []],
            "cannot_establish": syn["cannot_establish"] if syn else [],
            "unanswered_questions": [q for q in d.questions if q["status"] in ("unanswered", "insufficient_evidence")],
            "confidence": {"value": brief.get("confidence"), "reasons": brief.get("confidence_reasons") or [],
                           "state": "evaluated" if brief.get("confidence_reasons") else "not_evaluated"},
            "methodology": {
                "answer_type": (d.plan or {}).get("answer_type"),
                "required_criteria": (d.plan or {}).get("required_criteria") or (d.completion or {}).get("required_criteria") or [],
                "plan_notes": (d.plan or {}).get("notes") or [],
                "searches": [{k: x[k] for k in ("source", "query", "question", "perspective", "status", "new_items", "off_topic")}
                             for x in searches],
                "providers": sorted({x["source"] for x in searches}),
                "screened_by": (d.completion or {}).get("judged_by"),
                "sources_found": len(d.sources), "sources_read": len(read),
                "sources_rejected_or_unusable": sum(x["read_status"] == "unusable" for x in d.sources),
                "access": "abstracts only; no full text was read" if read and all(x.get("access") == "abstract_only" for x in read)
                else "mixed",
                "selection": [
                    "Search results are screened for fit with the question by the model before they enter the pool.",
                    "A claim counts for a question only when the model judges that it answers it; topical relevance alone never counts.",
                    "Two sources that share an author count as one team, so they cannot confirm each other.",
                    "For definitions and explanations, reviews and foundational works are ranked before specialised studies.",
                ],
            },
            "agent_interpretations": {
                "note": "Written by the model in its final answer. Wording only: never used as evidence.",
                "title": brief.get("title"), "suggested_hook": brief.get("suggested_hook"),
                "content_angles": brief.get("content_angles") or [], "audience_relevance": brief.get("audience_relevance"),
            },
            "unverified_hypotheses": {"items": [], "note": "The ResearchAgent does not generate hypotheses."},
            "bibliography": [
                {k: x.get(k) for k in ("reference_id", "title", "authors", "published", "venue", "doi", "url", "kind", "provider")}
                for x in d.sources if x["reference_id"] in cited
            ] or [{"title": x.get("title"), "url": x.get("url"), "published": x.get("published")} for x in brief.get("sources") or []],
            "audit": d.audit,
            "legacy_report": d.legacy_report,
        }

    def export_markdown(self, run_id: str) -> str:
        r = self.report(run_id)
        st = r["final_status"]
        out = [f"# {r['research_question']}", ""]
        if r["objectives"]:
            out += [f"**Objectives:** {r['objectives']}", ""]
        out += ["## Research status",
                f"**{st['research_state'] or 'not evaluated'}** (run {st['run_status']}; stop: {st['stop_reason']})", ""]
        if st.get("stop_cause_text"):
            out += [st["stop_cause_text"], ""]
        out += [f"- {x}" for x in st["reasons"]] + [""]
        out += ["## Direct answer", f"_{r['direct_answer']['note']}_", ""]
        out += [f"- {x['text']} [{', '.join(x['claims'])}] ({x['strength']})" for x in r["direct_answer"]["sentences"]] or \
               ["- No direct answer: no extracted claim answers the question."]
        out += ["", "## Synthesis by research question"]
        for q in r["executive_synthesis"]["questions"]:
            out.append(f"### Q{q['number']} ({q['status'].replace('_', ' ')}): {q['text']}")
            out += [f"- {x['text']} [{', '.join(x['claims'])}] ({x['strength']})" for x in q["sentences"]] or ["- No answering evidence."]
        out += ["", "## Main findings"]
        for f in r["main_findings"]:
            out += [f"- **[{f['label']}]** ({f['category'].replace('_', ' ')}, {f['verification'].replace('_', ' ')}) {f['claim']}",
                    f"  - Passage ({f['passage_location']}{', verbatim' if f['passage_verbatim'] else ', NOT found verbatim'}): \"{f['passage']}\"",
                    f"  - Source: {f['source']['title']} {f['source']['url'] or ''}"]
        if not r["main_findings"]:
            out.append("- No extracted claim answers the research question.")
        out += ["", "## Independent confirmations"]
        out += [f"- {c['a']} and {c['b']}: {c['point']}" for c in r["independent_confirmations"]] or ["- None found."]
        out += ["", f"## Contradictory evidence (checked: {r['contradiction_check']})"]
        out += [f"- {c['a']} vs {c['b']}: {c['point']}" for c in r["contradictory_evidence"]] or ["- None found."]
        conf = r["confidence"]
        out += ["", "## Limitations and uncertainty", f"Confidence: {conf['value'] if conf['value'] is not None else 'not evaluated'}"]
        out += [f"- {x}" for x in conf["reasons"]]
        out += [f"- {x}" for x in r["cannot_establish"]]
        out += [f"- \"{x['text']}\"" for x in r["limitations"]]
        out += ["", "## Unanswered questions"]
        out += [f"- Q{q['number']} ({q['status'].replace('_', ' ')}): {q['text']}" for q in r["unanswered_questions"]] or ["- None."]
        m = r["methodology"]
        out += ["", "## Methodology", f"- Answer type: {m['answer_type'] or 'not recorded'}; required criteria: {', '.join(m['required_criteria']) or 'all'}",
                f"- Providers: {', '.join(m['providers']) or 'none'}; {len(m['searches'])} searches; screening by {m['screened_by']}",
                f"- Sources: {m['sources_found']} found, {m['sources_read']} read, {m['sources_rejected_or_unusable']} unusable; {m['access']}"]
        out += [f"- {x}" for x in m["plan_notes"] + m["selection"]]
        out += ["", "## Bibliography"]
        out += [f"- {b.get('title')}. {', '.join((b.get('authors') or [])[:4])} ({(b.get('published') or '')[:4]}). {b.get('doi') or b.get('url') or ''}"
                for b in r["bibliography"]]
        a = r["audit"]
        out += ["", "## Audit"]
        if a:
            out += [f"**{a['audit_status'].replace('_', ' ')}**"] + [f"- Blocking: {x}" for x in a["blocking_issues"]]
            out += [f"- Warning: {x}" for x in a["warnings"]] + [f"- Required: {x}" for x in a["required_actions"]]
        else:
            out.append("- Not audited (saved before the auditor existed).")
        out += ["", "## Agent-generated wording (not evidence)", f"- Title: {r['agent_interpretations']['title']}",
                f"- Hook: {r['agent_interpretations']['suggested_hook']}"]
        return "\n".join(out) + "\n"

    # ── Evaluation ───────────────────────────────────────────────────────
    def metrics(self, run_id: str) -> dict[str, Any]:
        d = self.detail(run_id)
        m: list[Metric] = []

        def add(key: str, label: str, value: float | None, display: str, detail: str, *, group: str = "research_quality",
                higher: bool | None = True) -> None:
            m.append(Metric(key=key, label=label, group=group, state="evaluated" if value is not None else "not_evaluated",
                            value=value, display=display if value is not None else "Not evaluated", higher_is_better=higher,
                            detail=detail))

        read = [s for s in d.sources if s["read_status"] == "extracted"]
        topic_claims = [c for c in d.claims if 0 in c["answers"]]
        comp = d.completion or {}
        cov = comp.get("question_coverage") if d.completion else None
        add("question_coverage", "Research question coverage", cov, f"{cov:.0%}" if cov is not None else "",
            "Share of research questions answered by at least one extracted claim.")
        judged = [s for s in read if s["relevance_judged_by"] == "model"]
        rel = round(sum(s["assessment"]["relevance"] for s in judged) / len(judged), 2) if judged else None
        add("source_relevance", "Source relevance (read sources)", rel, f"{rel:.2f}" if rel is not None else "",
            "Mean model-judged relevance of the sources evidence was extracted from. Word-overlap estimates are excluded.")
        trace = round(sum(c["passage_verbatim"] for c in d.claims) / len(d.claims), 2) if d.claims else None
        add("evidence_traceability", "Evidence traceability", trace, f"{trace:.0%}" if trace is not None else "",
            "Share of claims whose supporting passage is found word for word in the stored source text.")
        groups = {s["independence_group"] for s in read if s["reference_id"] in {c["reference_id"] for c in topic_claims}}
        groups.discard(None)
        indep = float(len(groups)) if topic_claims else None
        add("source_independence", "Independent sources on the topic", indep, f"{int(indep)}" if indep is not None else "",
            "Sources answering the topic that share no author. Citation and dataset overlap are not yet checked.")
        ver = round(sum(c["verification"] == "independently_corroborated" for c in topic_claims) / len(topic_claims), 2) if topic_claims else None
        add("claim_verification", "Claims independently confirmed", ver, f"{ver:.0%}" if ver is not None else "",
            "Share of claims on the topic confirmed by a second, independent source.")
        counted = [r for r in d.relations if r["counted"]]
        contra = float(sum(r["relation"] == "contradicts" for r in counted)) if d.claims else None
        add("contradictions_detected", "Contradictions detected", contra, f"{int(contra)}" if contra is not None else "",
            "Number of contradictions found. Detection recall needs labelled test data and is not evaluated here.",
            higher=None)
        meth = round(sum(s["assessment"]["methodology"] != "not stated" for s in read) / len(read), 2) if read else None
        add("methodology_extraction", "Methodology identified", meth, f"{meth:.0%}" if meth is not None else "",
            "Share of read sources whose study design was recognised (from the abstract only).")
        lim = round(sum(bool(s["limitations"]) for s in read) / len(read), 2) if read else None
        add("limitation_extraction", "Limitations extracted", lim, f"{lim:.0%}" if lim is not None else "",
            "Share of read sources with at least one limitation quoted.")
        add("confidence_calibration", "Confidence calibration", None, "",
            "Needs human-labelled outcomes across many runs; not measurable from one run.")
        crit = comp.get("criteria") or {}
        needed = comp.get("required_criteria") or list(crit)
        met = sum(bool(crit.get(n)) for n in needed)
        done = round(met / len(needed), 2) if needed else None
        add("research_completion", "Required criteria met", done, f"{met}/{len(needed)}" if needed else "",
            f"Criteria required for a {comp.get('answer_type') or 'research'} question. Research state: "
            f"{d.research_state or 'not evaluated'}.")
        audit = d.audit
        blocking = float(len(audit["blocking_issues"])) if audit else None
        add("audit_blocking_issues", "Audit blocking issues", blocking, f"{int(blocking)}" if blocking is not None else "",
            "Issues the independent research audit found that keep the run from being complete.", higher=False)
        syn = d.synthesis
        if syn:
            kept = len(syn["direct_answer"]) + sum(len(q["sentences"]) for q in syn["questions"])
            total = kept + len(syn["rejected"])
            unsupported = round(len(syn["rejected"]) / total, 2) if total else None
        else:
            unsupported = None
        add("unsupported_claim_rate", "Synthesis sentences rejected", unsupported,
            f"{unsupported:.0%}" if unsupported is not None else "",
            "Share of drafted synthesis sentences removed because the cited evidence did not support them.", higher=False)
        dur = d.duration_ms / 1000 if d.duration_ms is not None else None
        add("execution_latency", "Execution time", dur, f"{dur:.1f} s" if dur is not None else "",
            "Wall-clock time of the investigation.", group="execution", higher=False)
        ran = [s for s in d.searches if s["status"] != "redundant"]
        ok = round(sum(s["status"] in ("ok", "empty") for s in ran) / len(ran), 2) if ran else None
        add("search_success", "Searches answered", ok, f"{ok:.0%}" if ok is not None else "",
            "Share of searches a provider answered (failures, timeouts and rate limits count against it).", group="execution")
        add("token_usage", "Model tokens used", None, "", "Token accounting is not implemented yet.", group="execution", higher=False)
        return {
            "run_id": run_id,
            "technical": {"run_status": d.status, "error": d.error, "stop_reason": d.stop_reason,
                          "succeeded": d.status == "completed"},
            "research": {"research_state": d.research_state, "reasons": d.state_reasons},
            "metrics": [x.model_dump() for x in m],
        }

    def compare(self, a: str, b: str) -> dict[str, Any]:
        ma, mb = self.metrics(a), self.metrics(b)
        rows = []
        for x, y in zip(ma["metrics"], mb["metrics"]):
            change = None
            if x["value"] is not None and y["value"] is not None and x["higher_is_better"] is not None:
                delta = y["value"] - x["value"]
                change = "same" if abs(delta) < 1e-9 else (
                    "improved" if (delta > 0) == x["higher_is_better"] else "deteriorated")
            rows.append({"key": x["key"], "label": x["label"], "a": x, "b": y, "change": change})
        qa = {q["text"]: q["status"] for q in self.detail(a).questions}
        qb = self.detail(b).questions
        return {
            "a": {"run_id": a, **ma["research"], **ma["technical"]},
            "b": {"run_id": b, **mb["research"], **mb["technical"]},
            "metrics": rows,
            "unresolved_in_b": [q for q in qb if q["status"] in ("unanswered", "insufficient_evidence", "contested")],
            "question_changes": [{"text": q["text"], "a": qa.get(q["text"]), "b": q["status"]} for q in qb if q["text"] in qa],
        }

    # ── Challenge ────────────────────────────────────────────────────────
    def challenge(self, run_id: str, req: ChallengeRequest) -> ChallengeResponse:
        d = self.detail(run_id)
        if d.status not in ("completed",):
            raise ControlCenterError(409, "not_finished", "Challenge an investigation after it has finished.")
        sources = {s["reference_id"]: s for s in d.sources}
        claims = {c["label"]: c for c in d.claims}
        k = req.kind

        if k == ChallengeKind.WHY_TRUST_SOURCE:
            src = sources.get(req.target or "") or sources.get((req.target or "").rpartition("#")[0])
            if src is None:
                raise ControlCenterError(422, "unknown_target", "Name a reference ID or claim label from this investigation.")
            a = src["assessment"]
            return ChallengeResponse(mode="answer", kind=k, answer={
                "reference_id": src["reference_id"], "title": src["title"], "kind": src["kind"],
                "provider": src["provider"], "assessment": a, "relevance_judged_by": src["relevance_judged_by"],
                "independence_group": src["independence_group"], "read_status": src["read_status"],
                "explanation": [
                    f"Record type: {src['kind'].replace('_', ' ')} (as stated by {src['provider']}).",
                    f"Credibility {a['credibility']:.2f}: base value for this record type, raised slightly by scholarly citations.",
                    f"Methodology: {a['methodology']} (recognised from the abstract wording).",
                    f"Quality {a['quality']:.2f} = 45% credibility + 35% methodology + 20% strength of stated findings.",
                    f"Relevance {a['relevance']:.2f}, judged by {'the model' if src['relevance_judged_by'] == 'model' else 'shared words only'}.",
                    "Popularity (stars, points, comments) never counts toward quality.",
                ],
            })
        if k == ChallengeKind.UNANSWERED_QUESTIONS:
            return ChallengeResponse(mode="answer", kind=k, answer={
                "questions": [q for q in d.questions if q["status"] != "answered"],
                "gaps": (d.completion or {}).get("gaps", []),
            })
        if k == ChallengeKind.METHODOLOGY:
            c = claims.get(req.target or "")
            if c is None:
                raise ControlCenterError(422, "unknown_target", "Name a claim label from this investigation.")
            src = sources.get(c["reference_id"], {})
            return ChallengeResponse(mode="answer", kind=k, answer={
                "claim": c, "methodology": (src.get("assessment") or {}).get("methodology"),
                "limitations": src.get("limitations", []),
                "note": "Methodology is recognised from the abstract only; the full paper was not read.",
            })
        if k == ChallengeKind.WHAT_WOULD_CHANGE:
            single = [c for c in d.claims if 0 in c["answers"] and c["verification"] == "single_source_support"]
            return ChallengeResponse(mode="answer", kind=k, answer={
                "points": [
                    *([f"{len(single)} claim(s) on the topic rest on a single source; an independent contradicting study would weaken them."]
                      if single else []),
                    *[f"Open: Q{q['number']} {q['text']}" for q in d.questions if q["status"] in ("unanswered", "insufficient_evidence")],
                    *[f"Disputed: {r['a']} vs {r['b']}: {r['point']}" for r in d.relations if r["counted"] and r["relation"] == "contradicts"],
                    *(d.brief or {}).get("confidence_reasons", []),
                ],
                "note": "Derived from the recorded evidence and confidence caps; no new research was run.",
            })

        # Research follow-ups: a new linked investigation; the original stays as it is.
        target_claim = claims.get(req.target or "")
        if k == ChallengeKind.FIND_COUNTER_EVIDENCE:
            text = target_claim["claim"] if target_claim else d.subject
            objectives = f"Search specifically for evidence AGAINST this conclusion, and for its limits: {text[:500]}"
        elif k == ChallengeKind.FIND_INDEPENDENT_CONFIRMATION:
            if target_claim is None:
                raise ControlCenterError(422, "unknown_target", "Name the claim label to confirm.")
            objectives = (f"Find an independent research team (different authors) that reports the same result as: "
                          f"{target_claim['claim'][:500]}")
        elif k == ChallengeKind.INVESTIGATE_CONTRADICTION:
            pair = next((r for r in d.relations if r["counted"] and r["relation"] == "contradicts"
                         and (not req.target or req.target in (r["a"], r["b"]))), None)
            if pair is None:
                raise ControlCenterError(422, "no_contradiction", "This investigation recorded no contradiction to investigate.")
            objectives = (f"Explain why these findings disagree (population, method, measure or conditions): "
                          f"\"{claims.get(pair['a'], {}).get('claim', pair['a'])[:300]}\" versus "
                          f"\"{claims.get(pair['b'], {}).get('claim', pair['b'])[:300]}\"")
        elif k == ChallengeKind.INVESTIGATE_OPEN_QUESTIONS:
            open_q = [q["text"] for q in d.questions if q["status"] in ("unanswered", "insufficient_evidence", "partially_answered")]
            if not open_q:
                raise ControlCenterError(422, "nothing_open", "Every research question of this investigation is answered.")
            objectives = "Answer these open research questions: " + " | ".join(open_q)[:900]
        else:
            if not req.question:
                raise ControlCenterError(422, "missing_question", "Write the question to investigate.")
            objectives = req.question
        child = self.start(
            InvestigationCreateRequest(subject=d.subject, objectives=objectives[:1000], max_react_iterations=req.max_react_iterations),
            parent_run_id=run_id, follow_up_kind=k.value, focus={"target": req.target, "question": req.question},
        )
        return ChallengeResponse(mode="investigation", kind=k, investigation=child)

    def resume(self, run_id: str) -> InvestigationSummary:
        """Continue an investigation that a provider outage stopped, as a linked follow-up run.

        The stopped run is never changed: its evidence and reasons stay as recorded. The follow-up asks the same
        question; searches the stopped run already made are answered from the discovery cache (DISCOVERY_CACHE_HOURS),
        so retrieval is not repeated against the APIs, and the evidence is judged again from the start.
        """
        self._dir(run_id)
        manifest = self._manifest(run_id) or {}
        state, cause = manifest.get("research_state"), manifest.get("stop_cause")
        resumable = state in PENDING_STATES or (state == "blocked" and cause in ("model_failure", "provider_failure"))
        if manifest.get("status") != "completed" or not resumable:
            raise ControlCenterError(409, "not_resumable",
                                     f"Only an investigation stopped by a provider outage can be resumed (state: {state}).")
        if not LLMClient(self.settings).providers:
            raise ControlCenterError(503, "no_provider", "No model provider is configured, so the evaluation cannot "
                                                         "continue. The investigation stays pending evaluation.")
        return self.start(
            InvestigationCreateRequest(subject=manifest["subject"], objectives=manifest.get("objectives"),
                                       max_react_iterations=int(manifest.get("max_react_iterations") or 8)),
            parent_run_id=run_id, follow_up_kind="resume_after_provider_failure",
        )


def _stage_for(event_type: str, data: dict[str, Any]) -> str | None:
    if event_type == "research.questions_set":
        return "planning"
    if event_type.startswith("discovery."):
        return "discovery"
    if event_type == "evidence.claims_extracted":
        return "evidence_acquisition"
    if event_type == "evidence.relations_updated":
        return "evidence_synthesis"
    if event_type in ("research.completion_check", "agent.final_rejected", "agent.final_accepted"):
        return "completion_check"
    if event_type == "research.synthesis_ready":
        return "evidence_synthesis"
    if event_type == "research.audit_completed":
        return "quality_audit"
    if event_type == "tool.execution_started" and data.get("tool_name") in ("discover", "extract_evidence"):
        return "discovery" if data["tool_name"] == "discover" else "evidence_acquisition"
    return None
