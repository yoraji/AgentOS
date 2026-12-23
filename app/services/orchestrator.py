import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Any

from app.agent.audience_intelligence import AudienceIntelligence
from app.agent.llm import LLMFailureError
from app.agent.performance_intelligence import PerformanceIntelligence
from app.agent.production_agent import ProductionAgent
from app.agent.quality_agent import QualityAgent
from app.agent.reference_sources import match_evergreen
from app.agent.react.engine import CancelCheck, ExecutionCancelledError, ReActEventCallback
from app.agent.research_agent import ResearchAgent
from app.agent.script_agent import ScriptAgent
from app.agent.topic_discovery import TopicDiscovery
from app.config import Settings, get_settings
from app.schemas import ContentPillar, OrchestrateResponse, TopicCandidate


class ContentOrchestrator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.researcher = ResearchAgent(self.settings)
        self.scriptwriter = ScriptAgent(self.settings)
        self.quality = QualityAgent(self.settings)
        self.production = ProductionAgent(self.settings)
        self.audience = AudienceIntelligence(self.settings)
        self.discovery = TopicDiscovery(self.settings)
        self.performance = PerformanceIntelligence(self.settings)

    @staticmethod
    def _emit(on_event: ReActEventCallback | None, event_type: str, data: dict[str, Any]) -> None:
        if on_event is None:
            return
        try:
            on_event(event_type, data)
        except Exception:
            pass

    @staticmethod
    def _check_cancel(cancel_check: CancelCheck | None, stage: str) -> None:
        if cancel_check is not None and cancel_check():
            raise ExecutionCancelledError(f"Pipeline cancelled cooperatively before {stage}")

    async def run(
        self,
        task: str | None = None,
        target_duration_seconds: int | None = None,
        max_react_iterations: int = 8,
        produce_media: bool = True,
        illustrate_scenes: bool = True,
        seed: int | None = None,
        pillar: ContentPillar | None = None,
        use_feedback: bool = True,
        discover_topic: bool = False,
        run_id: str | None = None,
        on_event: ReActEventCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> OrchestrateResponse:
        self._check_cancel(cancel_check, "topic_discovery")
        feedback = self.performance.feedback_context() if use_feedback else None
        selected_candidate: TopicCandidate | None = None
        if discover_topic or not task:
            self._emit(on_event, "run.stage_started", {"stage": "topic_discovery", "agent_name": "TopicDiscovery"})
            candidates = await self.discovery.discover(
                pillar=pillar,
                limit=1,
                include_live=True,
                pillar_weights=feedback["pillar_weights"] if feedback else None,
                hook_prior=feedback["hook_prior"] if feedback else None,
            )
            if not candidates:
                raise RuntimeError("Topic discovery found no candidates")
            selected_candidate = candidates[0]
            task = selected_candidate.topic
            pillar = selected_candidate.pillar
            self._emit(
                on_event,
                "run.stage_completed",
                {"stage": "topic_discovery", "agent_name": "TopicDiscovery", "topic": task, "pillar": str(pillar)},
            )

        assert task is not None
        known_topic = match_evergreen(task)
        if pillar is None and known_topic:
            pillar = known_topic["pillar"]
        slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")[:34] or "research"
        resolved_run_id = run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-pipeline-{slug}"
        work_dir = self.settings.output_dir / resolved_run_id
        work_dir.mkdir(parents=True, exist_ok=True)

        self._check_cancel(cancel_check, "research")
        self._emit(on_event, "run.stage_started", {"stage": "research", "agent_name": "ResearchAgent", "topic": task})
        research = await self.researcher.run(
            task,
            max_iterations=max_react_iterations,
            on_event=on_event,
            cancel_check=cancel_check,
        )
        (work_dir / "research_brief.json").write_text(research.brief.model_dump_json(indent=2), encoding="utf-8")
        (work_dir / "react_trace.json").write_text(
            "[" + ",\n".join(json.dumps(step, indent=2) for step in research.trace) + "\n]\n",
            encoding="utf-8",
        )
        if research.discovery:
            (work_dir / "discovery_report.json").write_text(json.dumps(research.discovery, indent=2), encoding="utf-8")
        self._emit(
            on_event,
            "run.stage_completed",
            {
                "stage": "research",
                "agent_name": "ResearchAgent",
                "stop_reason": research.stop_reason,
                "iterations": research.iterations,
                "sources": len(research.brief.sources),
                "claims": len(research.brief.verified_claims),
            },
        )

        if research.stop_reason == "provider_failure":
            # The evidence was gathered but never fully judged. A script built on it could state what no check
            # confirmed, so the pipeline stops here; the research is saved and pending evaluation.
            error = (research.discovery or {}).get("provider_error") or {}
            raise LLMFailureError(
                f"Research for {task!r} is pending evaluation: the model provider failed before the evidence was judged "
                f"({error.get('provider')} {error.get('category')}). The gathered research is saved in {work_dir}; "
                "no script was written."
            )

        self._check_cancel(cancel_check, "audience_intelligence")
        self._emit(on_event, "run.stage_started", {"stage": "audience_intelligence", "agent_name": "AudienceIntelligence"})
        brief = research.brief
        trend_signals = [selected_candidate.trend_signal] if selected_candidate and selected_candidate.trend_signal else None
        assessment = await self.audience.assess(
            task,
            brief=brief,
            trend_signals=trend_signals,
            pillar_hint=pillar,
        )
        (work_dir / "audience_assessment.json").write_text(assessment.model_dump_json(indent=2), encoding="utf-8")
        self._emit(
            on_event,
            "run.stage_completed",
            {
                "stage": "audience_intelligence",
                "agent_name": "AudienceIntelligence",
                "audience_score": assessment.audience_score,
                "evidence_score": assessment.evidence_score,
                "evidence_gap": assessment.evidence_gap,
            },
        )

        duration = target_duration_seconds or assessment.recommended_duration_seconds
        duration = max(15, min(90, duration))

        previous = None
        quality_feedback = None
        revisions = 0
        quality = None
        script = None

        for attempt in range(3):
            self._check_cancel(cancel_check, "scriptwriting")
            self._emit(
                on_event,
                "run.stage_started",
                {"stage": "scriptwriting", "agent_name": "ScriptAgent", "attempt": attempt + 1, "target_duration_seconds": duration},
            )
            script = await self.scriptwriter.write(brief, duration, quality_feedback, previous, audience=assessment)
            self._emit(
                on_event,
                "run.stage_completed",
                {"stage": "scriptwriting", "agent_name": "ScriptAgent", "attempt": attempt + 1, "beats": len(script.beats)},
            )
            self._check_cancel(cancel_check, "quality_gate")
            self._emit(
                on_event,
                "run.stage_started",
                {"stage": "quality_gate", "agent_name": "QualityAgent", "attempt": attempt + 1},
            )
            quality = await self.quality.evaluate(script, brief, duration, exclude_dir=work_dir)
            if assessment.evidence_gap:
                quality.revision_notes.append(
                    f"WARNING evidence_gap: audience potential ({assessment.audience_score}/10) outpaces verified evidence ({assessment.evidence_score}/10); claims remain strictly limited to verified sources."
                )
            (work_dir / f"quality_report_{attempt}.json").write_text(quality.model_dump_json(indent=2), encoding="utf-8")
            self._emit(
                on_event,
                "run.stage_completed",
                {
                    "stage": "quality_gate",
                    "agent_name": "QualityAgent",
                    "attempt": attempt + 1,
                    "approved": quality.approved,
                    "draft": quality.draft,
                    "fact_check_score": quality.fact_check_score,
                    "originality_score": quality.originality_score,
                    "script_score": quality.script_score,
                    "issues": quality.issues,
                },
            )
            # A draft is as good as the offline writer gets; another pass would return the same text.
            if quality.approved or quality.draft or attempt == 2:
                break
            previous = script
            quality_feedback = quality
            revisions += 1

        assert script is not None and quality is not None
        (work_dir / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
        (work_dir / "lesson.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
        if quality.evidence_graph is not None:
            (work_dir / "evidence_graph.json").write_text(quality.evidence_graph.model_dump_json(indent=2), encoding="utf-8")
        if quality.evidence_metrics is not None:
            record = {
                "run_id": resolved_run_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "topic": brief.topic,
                "content_pillar": assessment.content_pillar.value,
                "hook_type": assessment.hook_type.value,
                "target_duration_seconds": duration,
                "audience_score": assessment.audience_score,
                "evidence_score": assessment.evidence_score,
                "evidence_gap": assessment.evidence_gap,
                "react_iterations": research.iterations,
                "react_stop_reason": research.stop_reason,
                "approved": quality.approved,
                **quality.evidence_metrics.model_dump(),
            }
            with (self.settings.output_dir / "evidence_metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            with (self.settings.output_dir / "audience_metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        publish_status = (
            "pending_human_approval" if quality.approved
            else "draft_needs_review" if quality.draft
            else "blocked_by_quality_gate"
        )
        production = None
        if produce_media and (quality.approved or quality.draft):
            self._check_cancel(cancel_check, "production")
            self._emit(
                on_event,
                "run.stage_started",
                {"stage": "production", "agent_name": "ProductionAgent", "illustrate_scenes": illustrate_scenes},
            )
            production = await self.production.produce(
                script, work_dir, seed=seed, illustrate_scenes=illustrate_scenes
            )
            production.publish_status = publish_status
            (work_dir / "production_result.json").write_text(
                production.model_dump_json(indent=2), encoding="utf-8"
            )
            self._emit(
                on_event,
                "run.stage_completed",
                {
                    "stage": "production",
                    "agent_name": "ProductionAgent",
                    "video_path": production.video_path,
                    "image_provider": production.image_provider,
                    "tts_provider": production.tts_provider,
                    "publish_status": production.publish_status,
                },
            )
            if production.video_path:
                self._emit(
                    on_event,
                    "artifact.created",
                    {"artifact_type": "video", "path": production.video_path, "agent_name": "ProductionAgent"},
                )

        response = OrchestrateResponse(
            run_dir=str(work_dir.resolve()),
            research=brief,
            script=script,
            quality=quality,
            audience=assessment,
            production=production,
            script_revisions=revisions,
            react_stop_reason=research.stop_reason,
            react_iterations=research.iterations,
            react_trace=research.trace,
            publish_status=publish_status,
        )
        (work_dir / "orchestrator_result.json").write_text(response.model_dump_json(indent=2), encoding="utf-8")
        return response

    async def evaluate_iterations(
        self,
        task: str,
        budgets: tuple[int, ...] = (2, 4, 6, 8),
        target_duration_seconds: int = 30,
    ) -> list[dict]:
        results: list[dict] = []
        for budget in budgets:
            research = await self.researcher.run(task, max_iterations=budget)
            brief = research.brief
            script = await self.scriptwriter.write(brief, target_duration_seconds)
            quality = await self.quality.evaluate(
                script, brief, target_duration_seconds, check_duplicates=False
            )
            em = quality.evidence_metrics or brief.evidence_metrics
            results.append(
                {
                    "iteration_budget": budget,
                    "iterations_used": research.iterations,
                    "stop_reason": research.stop_reason,
                    "sources_retrieved": em.sources_retrieved if em else 0,
                    "sources_verified": em.sources_verified if em else 0,
                    "claims_extracted": em.claims_extracted if em else 0,
                    "corroborated_claims": em.corroborated_claims if em else 0,
                    "statements_checked": em.statements_checked if em else 0,
                    "unsupported_statements": em.unsupported_statements if em else 0,
                    "unsupported_rate": em.unsupported_rate if em else 0.0,
                    "verification_accuracy": em.verification_accuracy if em else 0.0,
                    "fact_check_score": quality.fact_check_score,
                    "script_score": quality.script_score,
                    "approved": quality.approved,
                    "confidence": brief.confidence,
                }
            )
            await asyncio.sleep(1.0)
        return results
