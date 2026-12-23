import os
import shutil
import time
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from app.agent.llm import PROVIDER_HEALTH
from app.config import Settings, get_settings
from app.control_center.agent_registry import AgentRegistry
from app.control_center.contracts import CapabilityStatus, ImplementationStatus, Page, RunStatus, SystemHealth, SystemOverview
from app.control_center.database import ControlCenterDB
from app.control_center.run_service import RunService


class SystemService:
    def __init__(
        self,
        db: ControlCenterDB,
        registry: AgentRegistry,
        run_service: RunService,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.registry = registry
        self.run_service = run_service
        self.settings = settings or get_settings()
        self.started_at = time.time()
        self.request_metrics: dict[str, Any] = {"total_requests": 0, "error_responses": 0, "auth_failures": 0, "total_latency_ms": 0.0}

    def health(self) -> SystemHealth:
        db_ok = False
        try:
            db_ok = self.db.ping()
        except Exception:
            pass
        ffmpeg_ok = False
        try:
            ffmpeg_ok = Path(imageio_ffmpeg.get_ffmpeg_exe()).exists()
        except Exception:
            pass
        fonts_ok = all(
            p.exists()
            for p in (self.settings.font_black_path, self.settings.font_bold_path, self.settings.font_regular_path)
        )
        storage_free = None
        storage_total = None
        storage_status = "unavailable"
        try:
            usage = shutil.disk_usage(self.settings.output_dir)
            storage_free = usage.free
            storage_total = usage.total
            storage_status = "low" if usage.free < 500 * 1024 * 1024 else "ok"
        except OSError:
            pass

        return SystemHealth(
            api_status="ok",
            database_status="ok" if db_ok else "error",
            storage_status=storage_status,
            storage_free_bytes=storage_free,
            storage_total_bytes=storage_total,
            ffmpeg_available=ffmpeg_ok,
            fonts_available=fonts_ok,
            background_tasks_active=self.run_service.active_worker_count(),
            provider_keys_configured={
                "openai": bool(self.settings.openai_api_key),
                "anthropic": bool(self.settings.anthropic_api_key),
                "gemini": bool(self.settings.gemini_api_key),
                "elevenlabs": bool(self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id),
                "creative_vision": bool(self.settings.creative_vision_model and self.settings.openai_api_key),
                "creative_asr": bool(self.settings.creative_asr_model and self.settings.openai_api_key),
            },
            recent_error_count=self.db.recent_error_count(),
            process=self._process_stats(),
            gpu_status="unavailable",
        )

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(
                capability_id="core_pipeline",
                name="Four-Agent Pipeline & Custom ReAct",
                status=ImplementationStatus.OPERATIONAL,
                summary="ResearchAgent → ScriptAgent → QualityAgent → ProductionAgent with bounded ReAct, EvidenceGraph, and cooperative cancellation.",
                verified_notes=["127/127 pre-existing unit tests passing", "Offline deterministic mode + optional LLM mode"],
            ),
            CapabilityStatus(
                capability_id="evaluation_engine",
                name="Post-Render Evaluation Engine (12 Dimensions)",
                status=ImplementationStatus.OPERATIONAL,
                summary="FFmpeg/Pillow deterministic analysis, EvidenceObservations, explicit FindingStates, and 7-state quality gate.",
                verified_notes=["Runnable via Control Center API and CLI", "Semantic-only dimensions abstain without VLM/ASR"],
            ),
            CapabilityStatus(
                capability_id="human_approvals",
                name="Human Approval Gate",
                status=ImplementationStatus.OPERATIONAL,
                summary="Persistent approval queue with confirmed approve/reject/request-revision decisions and approval.json audit records.",
                verified_notes=["No autonomous TikTok publishing exists or is permitted"],
            ),
            CapabilityStatus(
                capability_id="revision_controller",
                name="Selective Revision & Version Comparison",
                status=ImplementationStatus.PARTIAL,
                summary="RevisionController, AssetGraph, immutable versions/v<n>/, and VersionEvaluator are implemented and callable.",
                missing_components=[
                    "Unified closed-loop creative engine",
                    "Automatic VerificationCriterion evaluation after render",
                    "Migration of RevisionController from legacy 13-dim critic to 12-dim EvaluationReport",
                ],
            ),
            CapabilityStatus(
                capability_id="audience_intelligence",
                name="Audience & Performance Intelligence",
                status=ImplementationStatus.PARTIAL,
                summary="Editorial audience scoring and manual TikTok CSV/JSON import with Bayesian-shrunk growth index.",
                missing_components=["Direct TikTok Analytics API integration", "Imported performance dataset (0 videos currently stored)"],
            ),
            CapabilityStatus(
                capability_id="evaluator_calibration",
                name="Evaluator Calibration & Benchmark",
                status=ImplementationStatus.PARTIAL,
                summary="EvaluatorReliabilityMonitor computes agreement/calibration metrics when human labels are supplied.",
                missing_components=["Human-labeled benchmark dataset", "Completed calibration run (currently uncalibrated_no_human_labels)"],
            ),
            CapabilityStatus(
                capability_id="independent_auditor",
                name="Independent AI Auditor & Aggregator",
                status=ImplementationStatus.UNAVAILABLE,
                summary="Only Pydantic contracts (EvaluatorConfig, EvaluationDisagreement) exist; no auditor or aggregator runtime.",
                missing_components=["IndependentAIAuditor runtime", "EvaluationAggregator runtime", "Disagreement resolution workflow"],
            ),
            CapabilityStatus(
                capability_id="creative_memory",
                name="Creative Memory & Learning",
                status=ImplementationStatus.UNAVAILABLE,
                summary="Only CreativeLesson / EvidenceTier models exist; no persistent memory store or lesson validation loop.",
                missing_components=["CreativeMemory persistence store", "Evidence-tier promotion logic", "Human lesson review & rollback"],
            ),
            CapabilityStatus(
                capability_id="offline_media_quality",
                name="Offline Media Generation Quality",
                status=ImplementationStatus.PARTIAL,
                summary="Procedural visuals and offline ambient pad work offline, but lack spoken narration and exhibit zoompan saturation freezes.",
                missing_components=["Offline neural TTS", "Continuous non-saturating camera motion", "Higher-diversity offline visual generation"],
            ),
        ]

    def overview(self) -> SystemOverview:
        runs_failed, failed_total = self.db.list_runs(status=RunStatus.FAILED, page=1, page_size=10)
        approvals, pending_total = self.db.list_approvals(status="pending", page=1, page_size=10)
        crit_evals, crit_total = self.db.list_evaluations(decision_state="blocked_by_quality_gate", page=1, page_size=10)
        logs, log_total = self.db.list_logs(level="ERROR", page=1, page_size=10)
        return SystemOverview(
            health=self.health(),
            agents=self.registry.list_agents(),
            run_stats=self.db.run_stats(),
            recent_activity=self.db.recent_events(limit=25),
            priorities={
                "failed_runs": {"total": failed_total, "items": runs_failed},
                "pending_approvals": {"total": pending_total, "items": approvals},
                "blocked_evaluations": {"total": crit_total, "items": crit_evals},
                "recent_errors": {"total": log_total, "items": logs},
            },
            capabilities=self.capabilities(),
        )

    def providers(self) -> list[dict[str, Any]]:
        events = self.db.recent_events(limit=200)
        tool_events = [e for e in events if e.event_type.startswith("tool.execution")]
        last_success = next((e.timestamp for e in tool_events if e.event_type == "tool.execution_completed"), None)
        failures = [e for e in events if e.event_type == "tool.execution_failed"]
        claude_active = self.settings.active_llm_provider == "anthropic"
        gemini_active = self.settings.active_llm_provider == "gemini"
        chain = self.settings.llm_provider_chain
        health = PROVIDER_HEALTH.snapshot()

        def text_role(name: str) -> dict[str, Any]:
            """Where this provider sits in the text-model chain, and how it has answered since the server started."""
            role = "off" if name not in chain else "main" if chain.index(name) == 0 else f"fallback {chain.index(name)}"
            return {"text_chain_role": role, "health": health.get(name)}

        def fallback(name: str, label: str, model: str, key: str | None, extra: dict[str, Any]) -> dict[str, Any]:
            used = name in chain
            return {
                "provider_id": name, "name": label, "configured": used,
                "availability": "configured_unverified" if used else "not_configured",
                "models": {"chat": model, **extra}, "api_key": "[REDACTED]" if key else None,
                "last_successful_tool_at": None, "recent_tool_failures": 0, "cost_tracking": "unavailable",
                **text_role(name),
            }

        rows = [
            {
                "provider_id": "google_gemini",
                "name": "Google Gemini (text LLM)",
                "configured": gemini_active,
                "availability": "configured_unverified" if gemini_active else "not_configured",
                "models": {"chat": self.settings.gemini_model},
                "api_key": "[REDACTED]" if self.settings.gemini_api_key else None,
                "last_successful_tool_at": last_success if gemini_active else None,
                "recent_tool_failures": len(failures) if gemini_active else 0,
                "cost_tracking": "unavailable",
                **text_role("gemini"),
            },
            fallback("groq", "Groq (free text LLM, fallback)", self.settings.groq_model, self.settings.groq_api_key,
                     {"reasoning_effort": self.settings.groq_reasoning_effort or "provider default"}),
            fallback("openrouter", "OpenRouter (free text LLM, fallback)", self.settings.openrouter_model,
                     self.settings.openrouter_api_key, {}),
            fallback("mistral", "Mistral (free text LLM, fallback)", self.settings.mistral_model,
                     self.settings.mistral_api_key, {}),
            {
                "provider_id": "anthropic_claude",
                "name": "Anthropic Claude (text LLM)",
                "configured": claude_active,
                "availability": "configured_unverified" if claude_active else "not_configured",
                "models": {"chat": self.settings.anthropic_model, "effort": self.settings.anthropic_effort},
                "api_key": "[REDACTED]" if self.settings.anthropic_api_key else None,
                "last_successful_tool_at": last_success if claude_active else None,
                "recent_tool_failures": len(failures) if claude_active else 0,
                "cost_tracking": "unavailable",
                **text_role("anthropic"),
            },
            {
                "provider_id": "openai_compatible",
                "name": "OpenAI-Compatible LLM / Images / TTS",
                "configured": bool(self.settings.openai_api_key),
                "availability": "configured_unverified" if self.settings.openai_api_key else "not_configured",
                "models": {
                    "chat": self.settings.openai_model,
                    "image": self.settings.openai_image_model,
                    "tts_voice": self.settings.openai_tts_voice,
                    "vision": self.settings.creative_vision_model,
                    "asr": self.settings.creative_asr_model,
                },
                "api_key": "[REDACTED]" if self.settings.openai_api_key else None,
                "last_successful_tool_at": last_success if self.settings.openai_api_key else None,
                "recent_tool_failures": len(failures) if self.settings.openai_api_key else 0,
                "cost_tracking": "unavailable",
            },
            {
                "provider_id": "elevenlabs",
                "name": "ElevenLabs TTS",
                "configured": bool(self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id),
                "availability": "configured_unverified" if (self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id) else "not_configured",
                "models": {"voice_id_configured": bool(self.settings.elevenlabs_voice_id)},
                "api_key": "[REDACTED]" if self.settings.elevenlabs_api_key else None,
                "last_successful_tool_at": None,
                "recent_tool_failures": 0,
                "cost_tracking": "unavailable",
            },
            {
                "provider_id": "pollinations",
                "name": "Pollinations Flux (keyless image fallback)",
                "configured": True,
                "availability": "keyless_external_rate_limited",
                "models": {"image": self.settings.pollinations_model, "enhance": self.settings.pollinations_enhance},
                "api_key": None,
                "last_successful_tool_at": None,
                "recent_tool_failures": 0,
                "cost_tracking": "free_tier",
            },
            {
                "provider_id": "local_deterministic",
                "name": "Local Offline Backends (FFmpeg / Pillow / OpenAlex / arXiv)",
                "configured": True,
                "availability": "operational",
                "models": {"analysis": "ffmpeg+pillow", "research": "openalex+arxiv_atom"},
                "api_key": None,
                "last_successful_tool_at": last_success,
                "recent_tool_failures": len(failures),
                "cost_tracking": "zero_cost",
            },
        ]
        return rows

    def list_logs(
        self,
        *,
        run_id: str | None = None,
        level: str | None = None,
        search: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> Page[dict[str, Any]]:
        rows, total = self.db.list_logs(run_id=run_id, level=level, search=search, page=page, page_size=page_size)
        return Page(items=rows, total=total, page=max(1, page), page_size=max(1, min(200, page_size)))

    def record_request(self, *, latency_ms: float, status_code: int) -> None:
        self.request_metrics["total_requests"] += 1
        self.request_metrics["total_latency_ms"] += latency_ms
        if status_code >= 400:
            self.request_metrics["error_responses"] += 1
        if status_code in (401, 403):
            self.request_metrics["auth_failures"] += 1

    def api_metrics(self) -> dict[str, Any]:
        total = self.request_metrics["total_requests"]
        return {
            **self.request_metrics,
            "average_latency_ms": round(self.request_metrics["total_latency_ms"] / total, 2) if total else 0.0,
            "uptime_seconds": round(time.time() - self.started_at, 1),
        }

    @staticmethod
    def _process_stats() -> dict[str, Any]:
        stats: dict[str, Any] = {"pid": os.getpid()}
        try:
            stats["load_average_1m"] = round(os.getloadavg()[0], 2)
        except (AttributeError, OSError):
            stats["load_average_1m"] = None
        status_path = Path("/proc/self/status")
        if status_path.exists():
            try:
                for line in status_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("VmRSS:"):
                        stats["rss_bytes"] = int(line.split()[1]) * 1024
                    elif line.startswith("VmSize:"):
                        stats["virtual_memory_bytes"] = int(line.split()[1]) * 1024
            except (OSError, ValueError, IndexError):
                pass
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            stats["cpu_user_seconds"] = round(usage.ru_utime, 3)
            stats["cpu_system_seconds"] = round(usage.ru_stime, 3)
            if "rss_bytes" not in stats:
                stats["rss_bytes"] = int(usage.ru_maxrss) * 1024
        except Exception:
            pass
        stats["gpu"] = "unavailable"
        return stats
