from typing import Any

from app.agent.creative.revision_controller import RevisionController
from app.agent.production_agent import ProductionAgent
from app.agent.react.registry import ToolRegistry
from app.agent.research_agent import ResearchAgent
from app.config import Settings, get_settings
from app.control_center.contracts import AgentDetail, AgentSummary, ImplementationStatus, OperationalState, ToolSummary
from app.control_center.database import ControlCenterDB
from app.control_center.security import redact_config


class AgentRegistry:
    def __init__(self, db: ControlCenterDB, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()

    def _definitions(self) -> list[dict[str, Any]]:
        active = self.settings.active_llm_provider
        has_llm = active is not None
        llm_provider = {"anthropic": "anthropic_claude", "openai": "openai_compatible"}.get(active or "", "offline_deterministic")
        llm_model = self.settings.active_llm_model or "deterministic_policy"
        return [
            {
                "agent_id": "research_agent",
                "name": "ResearchAgent",
                "purpose": "Discovers scholarly sources, verifies metadata, and extracts verbatim claims into an EvidenceGraph.",
                "responsibilities": [
                    "Topic research and source discovery (arXiv, OpenAlex, Crossref, Semantic Scholar; GitHub and Hacker News as context only)",
                    "Canonical metadata and abstract verification",
                    "Verbatim claim and limitation extraction",
                    "Audience relevance scoring and EvidenceGraph construction",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": llm_provider,
                "model_identifier": llm_model,
                "dependencies": ["ReActEngine", "arXiv Atom API", "OpenAlex API", "Crossref API", "Semantic Scholar API", "GitHub search API", "Hacker News (Algolia) API", "EvidenceGraph", "LLMClient (optional)"],
                "tools": ResearchAgent(self.settings).registry.describe(),
                "configuration": {
                    "decision_mode": "llm_json" if has_llm else "research_offline_policy",
                    "max_iterations_clamp": [1, 10],
                    "default_max_iterations": 8,
                    "wall_clock_seconds": 150.0,
                    "repeated_action_guard": 3,
                },
                "notes": ["Tool arguments validated by Pydantic; unregistered tools rejected."],
            },
            {
                "agent_id": "script_agent",
                "name": "ScriptAgent",
                "purpose": "Transforms a verified ResearchBrief into a retention-structured 20/30/45/60s vertical video script.",
                "responsibilities": [
                    "Hook, explanation, pattern-shift/example, and payoff/CTA beat composition",
                    "Duration-aware spoken word budgeting (2.25 words/sec ±15%)",
                    "Pillar-aware attribution, hashtags, and visual prompt normalization (≤500 chars)",
                    "Targeted script revisions on QualityAgent rejection",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": llm_provider,
                "model_identifier": llm_model,
                "dependencies": ["ResearchBrief", "AudienceAssessment", "EducatorAgent (fallback)", "normalize_visual_prompt", "LLMClient (optional)"],
                "tools": [],
                "configuration": {
                    "supported_durations_seconds": [20, 30, 45, 60],
                    "max_drafts_per_run": 3,
                    "max_visual_prompt_chars": 500,
                },
                "notes": ["Direct composition agent; does not run an autonomous tool loop."],
            },
            {
                "agent_id": "quality_agent",
                "name": "QualityAgent",
                "purpose": "Pre-production quality gate verifying factual grounding, originality, and script pacing before rendering.",
                "responsibilities": [
                    "Per-sentence EvidenceGraph verification (numbers, polarity, source attribution)",
                    "Cross-run duplicate topic detection against output/*/lesson.json",
                    "LessonCriticAgent pacing, hook, clarity, cliché, and payoff checks",
                    "Blocks unapproved scripts from entering ProductionAgent",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": llm_provider,
                "model_identifier": llm_model,
                "dependencies": ["EvidenceGraph", "LessonCriticAgent", "output/*/lesson.json corpus"],
                "tools": [],
                "configuration": {
                    "stage": "pre_production",
                    "distinct_from": "EvaluationEngine (post-render creative evaluation)",
                },
                "notes": ["Factual integrity is evaluated independently of audience appeal or creative scores."],
            },
            {
                "agent_id": "production_agent",
                "name": "ProductionAgent",
                "purpose": "Renders cinematic 1080×1920 vertical videos with illustrated scenes, typography overlays, audio, and poster QA.",
                "responsibilities": [
                    "Visual briefs and per-scene cinematic illustration (OpenAI / Pollinations Flux / procedural fallback)",
                    "9-point poster quality verification (safe zones, contrast, sharpness, borders, watermarks)",
                    "Voiceover synthesis (ElevenLabs / OpenAI TTS / offline ambient pad)",
                    "FFmpeg zoompan rendering, overlay compositing, concat, and audio muxing",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": self.settings.image_provider,
                "model_identifier": self.settings.openai_image_model if self.settings.openai_api_key else self.settings.pollinations_model,
                "dependencies": ["LessonArtDirector", "CinematicImageService", "PosterRenderer", "QualityVerifier", "TTSService", "VideoRenderer", "FFmpeg"],
                "tools": [],
                "configuration": {
                    "resolution": f"{self.settings.video_width}x{self.settings.video_height}",
                    "fps": self.settings.video_fps,
                    "image_provider": self.settings.image_provider,
                    "tts_configured": bool((self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id) or self.settings.openai_api_key),
                },
                "notes": ["Offline mode uses a procedural dojo fallback and an ambient pad without speech."],
            },
            {
                "agent_id": "evaluation_engine",
                "name": "Creative Evaluation Engine",
                "purpose": "Post-render multimodal inspection producing 12-dimension EvaluationReports with explicit finding states and quality gates.",
                "responsibilities": [
                    "FFmpeg/Pillow frame, ROI motion, frozen-tail, black/blank, repeat, audio, and caption checks",
                    "Optional VLM keyframe relevance and ASR transcript alignment",
                    "EvidenceObservation provenance (deterministic vs model interpretation)",
                    "7-state quality gate separating creative, technical, and factual tracks",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": "local_ffmpeg_pillow" + ("+openai_vlm" if self.settings.creative_vision_model else ""),
                "model_identifier": self.settings.creative_vision_model or "deterministic-rubric (v3.1.0)",
                "dependencies": ["EvaluationContextBuilder", "VideoAnalyzer", "CreativeCritic", "EvidenceGraph", "evaluate_gate"],
                "tools": [],
                "configuration": {
                    "schema_version": "3.1.0",
                    "dimensions": 12,
                    "asr_configured": bool(self.settings.creative_asr_model),
                    "vlm_configured": bool(self.settings.creative_vision_model),
                },
                "notes": [
                    "Semantic-only dimensions abstain (score=None) when no VLM/ASR is configured.",
                    "Evaluator is uncalibrated: no completed human-labeled benchmark exists yet.",
                ],
            },
            {
                "agent_id": "revision_controller",
                "name": "Improvement & Revision Controller",
                "purpose": "Plans and executes selective, content-addressed revisions into immutable versions/v<n>/ directories.",
                "responsibilities": [
                    "Minimal change-set planning by root cause and component owner",
                    "Asset DAG invalidation and selective scene/audio/prompt regeneration",
                    "ReAct-bounded revision execution with regeneration budgets",
                    "Version comparison with factual, technical, and score-regression vetoes",
                ],
                "implementation_status": ImplementationStatus.PARTIAL,
                "model_provider": llm_provider,
                "model_identifier": llm_model,
                "dependencies": ["ReActEngine", "ImprovementPlanner", "AssetGraph", "VersionEvaluator", "ProductionAgent", "QualityAgent"],
                "tools": self._revision_tools(),
                "configuration": {
                    "immutable_versions": True,
                    "auto_verification_criteria_evaluated": False,
                    "unified_creative_engine": False,
                },
                "notes": [
                    "Partial: RevisionController uses the legacy 13-dimension CreativeCritic internally rather than the Phase 2 EvaluationReport.",
                    "Post-render VerificationCriterion auto-evaluation and the unified closed-loop engine are not implemented.",
                ],
            },
            {
                "agent_id": "audience_intelligence",
                "name": "Audience Intelligence",
                "purpose": "Scores editorial audience potential separately from factual evidence and flags evidence gaps.",
                "responsibilities": [
                    "6 audience dimensions plus optional real trend signals",
                    "Independent evidence_score and evidence_gap flagging",
                    "Duration and pillar recommendations (never a virality prediction)",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": llm_provider,
                "model_identifier": llm_model,
                "dependencies": ["ResearchBrief", "EvidenceMetrics", "TrendSignal (optional)"],
                "tools": [],
                "configuration": {"is_virality_prediction": False},
                "notes": [],
            },
            {
                "agent_id": "performance_intelligence",
                "name": "Performance Intelligence",
                "purpose": "Imports real TikTok Studio analytics exports and computes Bayesian-shrunk growth insights and experiments.",
                "responsibilities": [
                    "Manual CSV/JSON import linked to AgentOS runs",
                    "Growth index (retention 40%, shares/1k 25%, follows/1k 20%, saves/1k 15%)",
                    "Minimum-sample guards and Bayesian shrinkage for pillar/hook feedback",
                ],
                "implementation_status": ImplementationStatus.OPERATIONAL,
                "model_provider": "local_statistics",
                "model_identifier": "bayesian_shrinkage_v1",
                "dependencies": ["output/performance/videos.jsonl", "output/performance/experiments.json"],
                "tools": [],
                "configuration": {"min_sample_size": 5, "min_bucket_size": 3, "prior_strength": 3.0, "direct_tiktok_api": False},
                "notes": ["No direct TikTok API integration; metrics come exclusively from manual exports."],
            },
            {
                "agent_id": "independent_auditor",
                "name": "Independent AI Auditor",
                "purpose": "Planned independent second-pass evaluator to challenge primary evaluation findings.",
                "responsibilities": ["Planned: independent weakness detection and primary/auditor disagreement resolution"],
                "implementation_status": ImplementationStatus.UNAVAILABLE,
                "model_provider": None,
                "model_identifier": None,
                "dependencies": ["EvaluationDisagreement contract (defined)", "Auditor runtime (missing)", "EvaluationAggregator (missing)"],
                "tools": [],
                "configuration": {},
                "notes": ["Contracts exist in contracts.py, but no IndependentAIAuditor or EvaluationAggregator runtime is implemented."],
            },
            {
                "agent_id": "creative_memory",
                "name": "Creative Memory",
                "purpose": "Planned three-tier memory separating internal AI critiques, human feedback, and real audience outcomes.",
                "responsibilities": ["Planned: lesson lifecycle, provenance tiers, human review, and rollback"],
                "implementation_status": ImplementationStatus.UNAVAILABLE,
                "model_provider": None,
                "model_identifier": None,
                "dependencies": ["CreativeLesson / EvidenceTier models (defined)", "Persistence store (missing)"],
                "tools": [],
                "configuration": {},
                "notes": ["Only Pydantic models exist; no persistent CreativeMemory store is implemented."],
            },
        ]

    @staticmethod
    def _revision_tools() -> list[dict[str, Any]]:
        from app.agent.creative import revision_controller as rc

        return [
            {"name": "analyze_video", "description": "Inspect rendered MP4 frames, scenes, motion, blanks, and audio.", "parameters": rc.AnalyzeVideoArgs.model_json_schema(), "timeout_seconds": 120.0},
            {"name": "evaluate_creative_quality", "description": "Score a rendered video across the 13-dimension creative rubric.", "parameters": rc.EvaluateCreativeArgs.model_json_schema(), "timeout_seconds": 60.0},
            {"name": "create_revision_plan", "description": "Create a minimal, dependency-aware revision plan from an evaluation.", "parameters": rc.CreateRevisionPlanArgs.model_json_schema(), "timeout_seconds": 30.0},
            {"name": "revise_script_beat", "description": "Rewrite selected script beats and re-verify facts with QualityAgent.", "parameters": rc.ReviseScriptBeatArgs.model_json_schema(), "timeout_seconds": 120.0},
            {"name": "revise_visual_prompt", "description": "Rewrite selected visual prompts while preserving Sensei identity and length limits.", "parameters": rc.ReviseVisualPromptArgs.model_json_schema(), "timeout_seconds": 120.0},
            {"name": "regenerate_scene", "description": "Regenerate only the specified scene images.", "parameters": rc.RegenerateSceneArgs.model_json_schema(), "timeout_seconds": 240.0},
            {"name": "regenerate_voiceover", "description": "Regenerate narration only for changed or damaged beats.", "parameters": rc.RegenerateVoiceoverArgs.model_json_schema(), "timeout_seconds": 180.0},
            {"name": "adjust_motion_profile", "description": "Update camera motion continuity and cut/fade transitions.", "parameters": rc.AdjustMotionProfileArgs.model_json_schema(), "timeout_seconds": 30.0},
            {"name": "render_video", "description": "Reassemble the video reusing all valid unchanged assets.", "parameters": rc.RenderVideoArgs.model_json_schema(), "timeout_seconds": 240.0},
            {"name": "compare_video_versions", "description": "Compare base and candidate versions with factual/technical regression gates.", "parameters": rc.CompareVersionsArgs.model_json_schema(), "timeout_seconds": 30.0},
        ]

    def list_agents(self) -> list[AgentSummary]:
        stats = self.db.agent_event_stats()
        summaries: list[AgentSummary] = []
        for spec in self._definitions():
            s = stats.get(spec["agent_id"], {})
            state = self._operational_state(spec["implementation_status"], s)
            summaries.append(
                AgentSummary(
                    agent_id=spec["agent_id"],
                    name=spec["name"],
                    purpose=spec["purpose"],
                    responsibilities=spec["responsibilities"],
                    implementation_status=spec["implementation_status"],
                    operational_state=state,
                    model_provider=spec["model_provider"],
                    model_identifier=spec["model_identifier"],
                    tool_count=len(spec["tools"]),
                    dependencies=spec["dependencies"],
                    active_runs=1 if s.get("active") else 0,
                    total_executions=int(s.get("executions", 0)),
                    failed_executions=int(s.get("failures", 0)),
                    last_execution_at=s.get("last_execution_at"),
                    notes=spec["notes"],
                )
            )
        return summaries

    @staticmethod
    def _operational_state(impl: ImplementationStatus, stats: dict[str, Any]) -> OperationalState:
        if impl == ImplementationStatus.UNAVAILABLE:
            return OperationalState.UNAVAILABLE
        if stats.get("active"):
            return OperationalState.RUNNING
        if stats.get("executions", 0) == 0:
            return OperationalState.IDLE
        if stats.get("failures", 0) > 0:
            return OperationalState.FAILED
        return OperationalState.IDLE

    def get_agent(self, agent_id: str) -> AgentDetail | None:
        spec = next((d for d in self._definitions() if d["agent_id"] == agent_id), None)
        if spec is None:
            return None
        stats = self.db.agent_event_stats().get(agent_id, {})
        state = self._operational_state(spec["implementation_status"], stats)
        recent_events = self.db.recent_events(limit=30, agent_id=agent_id)
        errors = [e for e in recent_events if e.severity in ("error", "critical") or e.event_type.endswith("failed")]
        executions: dict[str, dict[str, Any]] = {}
        for ev in recent_events:
            if ev.event_type in ("agent.started", "run.stage_started"):
                executions.setdefault(ev.run_id, {"run_id": ev.run_id, "started_at": ev.timestamp, "events": 0})
                executions[ev.run_id]["events"] += 1
            elif ev.run_id in executions:
                executions[ev.run_id]["events"] += 1
        safe_config = redact_config(self.settings)
        return AgentDetail(
            agent_id=spec["agent_id"],
            name=spec["name"],
            purpose=spec["purpose"],
            responsibilities=spec["responsibilities"],
            implementation_status=spec["implementation_status"],
            operational_state=state,
            model_provider=spec["model_provider"],
            model_identifier=spec["model_identifier"],
            tool_count=len(spec["tools"]),
            dependencies=spec["dependencies"],
            active_runs=1 if stats.get("active") else 0,
            total_executions=int(stats.get("executions", 0)),
            failed_executions=int(stats.get("failures", 0)),
            last_execution_at=stats.get("last_execution_at"),
            notes=spec["notes"],
            configuration={**spec["configuration"], "provider_api_key_present": self.settings.active_llm_provider is not None, "output_dir": safe_config["output_dir"]},
            recent_executions=list(executions.values())[:10],
            recent_errors=[e.model_dump(mode="json") for e in errors[:10]],
        )

    def list_tools(self, agent_id: str | None = None) -> list[ToolSummary]:
        stats = self.db.tool_event_stats()
        tools: list[ToolSummary] = []
        for spec in self._definitions():
            if agent_id and spec["agent_id"] != agent_id:
                continue
            if spec["implementation_status"] == ImplementationStatus.UNAVAILABLE:
                continue
            for t in spec["tools"]:
                st = stats.get(t["name"], {})
                tools.append(
                    ToolSummary(
                        name=t["name"],
                        description=t["description"],
                        owner_agent=spec["agent_id"],
                        parameters=t["parameters"],
                        timeout_seconds=float(t["timeout_seconds"]),
                        available=True,
                        permissions=["network_read"] if spec["agent_id"] == "research_agent" else ["filesystem_run_scoped"],
                        total_calls=int(st.get("total_calls", 0)),
                        successful_calls=int(st.get("successful_calls", 0)),
                        failed_calls=int(st.get("failed_calls", 0)),
                        last_executed_at=st.get("last_executed_at"),
                    )
                )
        return tools
