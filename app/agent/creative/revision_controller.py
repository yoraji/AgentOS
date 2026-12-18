import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.creative.asset_graph import AssetGraph, hash_file, hash_text
from app.agent.creative.critic import CreativeCritic
from app.agent.creative.improvement_planner import ImprovementPlanner
from app.agent.creative.models import (
    CreativeEvaluation,
    CreativeOutcome,
    CreativePolicy,
    CreativeWeakness,
    OwnerComponent,
    RevisionPlan,
    VersionComparison,
    VideoAnalysisReport,
)
from app.agent.creative.policy import load_policy
from app.agent.creative.version_evaluator import VersionEvaluator
from app.agent.creative.video_analyzer import VideoAnalyzer
from app.agent.critic import BANNED_CLICHES
from app.agent.evidence_graph import EvidenceGraph
from app.agent.llm import LLMClient
from app.agent.production_agent import ProductionAgent
from app.agent.prompt_utils import COMPACT_CHARACTER_ANCHOR, COMPACT_STYLE_ANCHOR, normalize_visual_prompt
from app.agent.quality_agent import QualityAgent
from app.agent.react.engine import ReActEngine
from app.agent.react.registry import ToolRegistry
from app.agent.react.state import ReActDecision, ReActState
from app.config import Settings, get_settings
from app.schemas import AudienceAssessment, LessonBeat, LessonPackage, QualityReport, ResearchBrief, VisualBrief


class StrictArgs(BaseModel):
    model_config = {"extra": "forbid"}


class AnalyzeVideoArgs(StrictArgs):
    video_path: str = Field(min_length=1, max_length=500)


class EvaluateCreativeArgs(StrictArgs):
    video_path: str = Field(min_length=1, max_length=500)
    version: int = Field(default=1, ge=1, le=20)


class CreateRevisionPlanArgs(StrictArgs):
    evaluation_id: str = Field(min_length=3, max_length=120)


class ReviseScriptBeatArgs(StrictArgs):
    beat_indices: list[int] = Field(min_length=1, max_length=6)
    instruction: str = Field(min_length=5, max_length=900)


class ReviseVisualPromptArgs(StrictArgs):
    beat_indices: list[int] = Field(min_length=1, max_length=6)
    instruction: str = Field(min_length=5, max_length=900)


class RegenerateSceneArgs(StrictArgs):
    beat_indices: list[int] = Field(min_length=1, max_length=6)


class RegenerateVoiceoverArgs(StrictArgs):
    beat_indices: list[int] = Field(min_length=1, max_length=6)


class AdjustMotionProfileArgs(StrictArgs):
    motion_profile: Literal["dynamic", "static"] = "dynamic"
    transition: Literal["cut", "fade"] = "cut"


class RenderVideoArgs(StrictArgs):
    pass


class CompareVersionsArgs(StrictArgs):
    base_version: int = Field(ge=1, le=20)
    candidate_version: int = Field(ge=1, le=20)


REVISION_REACT_SYSTEM_TEMPLATE = """You are the reasoning core of the {agent_name} for a vertical TikTok video pipeline.
You operate in a strict ReAct loop: Thought -> Action -> Observation, repeating until you return a Final result.

Security and operating rules:
- You may ONLY call tools listed in the Tool Registry below. Never request shell, Python eval, or unregistered tools.
- Call at most ONE tool per turn with arguments matching its JSON schema.
- Inspect video_path only inside the current run or configured output directory.
- Read every Observation carefully. If a tool returns an error or rejected_by_quality_gate, do NOT repeat the same arguments; adapt or stop.
- Preserve verified claims and unaffected scene assets; never invent facts, numbers, or timestamps.
- Stop as soon as the planned revision is rendered and compared against the base version.

Available tools:
{tools_json}

Return ONLY valid JSON in one of these two forms:
1) To call a tool:
{{"thought": "why you are calling this tool now", "action": "tool_name", "arguments": {{...}}}}
2) To finish:
{{"thought": "why the task is complete", "final": {{...structured result...}}}}"""


@dataclass
class RevisionSession:
    run_dir: Path
    project_run_dir: Path
    base_version: int
    target_version: int
    version_dir: Path
    base_lesson: LessonPackage
    lesson: LessonPackage
    plan: RevisionPlan
    asset_graph: AssetGraph
    brief: ResearchBrief | None = None
    audience: AudienceAssessment | None = None
    base_evaluation: CreativeEvaluation | None = None
    reports: dict[int, VideoAnalysisReport] = field(default_factory=dict)
    evaluations: dict[int, CreativeEvaluation] = field(default_factory=dict)
    qualities: dict[int, QualityReport] = field(default_factory=dict)
    comparisons: list[VersionComparison] = field(default_factory=list)
    generated_scene_paths: dict[int, Path] = field(default_factory=dict)
    generated_audio_paths: dict[int, Path] = field(default_factory=dict)
    regenerated_scene_count: int = 0
    motion_profile: str = "dynamic"
    transition: str = "cut"
    rendered: bool = False
    completed_actions: set[str] = field(default_factory=set)
    failed_actions: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)


class RevisionPolicy:
    def __init__(self, plan: RevisionPlan, session: RevisionSession) -> None:
        self.plan = plan
        self.session = session

    def decide(self, state: ReActState) -> ReActDecision:
        self._record_step_failures(state)
        has_script_revision = any(
            a.action_type == "revise_script_beat" and a.action_type not in self.session.failed_actions
            for a in self.plan.actions
        )
        blocked_ids = {
            a.action_id for a in self.plan.actions if a.action_type in self.session.failed_actions
        }
        changed = True
        while changed:
            changed = False
            for action in self.plan.actions:
                if action.action_id not in blocked_ids and any(dep in blocked_ids for dep in action.depends_on):
                    blocked_ids.add(action.action_id)
                    changed = True

        for action in self.plan.actions:
            if action.action_id in self.session.completed_actions or action.action_id in blocked_ids:
                continue
            if action.action_type == "review_facts" and has_script_revision:
                self.session.completed_actions.add(action.action_id)
                continue
            if action.action_type == "render_video" and self.session.regenerated_scene_count == 0 and self.session.rendered:
                self.session.completed_actions.add(action.action_id)
                continue
            args = self._args_for(action)
            thought = (
                f"Executing planned {action.action_type} ({action.action_id}) for beats {action.beat_indices}: "
                f"{action.instruction[:160]}"
            )
            return ReActDecision(thought=thought, action=action.action_type, arguments=args)

        if "compare" not in self.session.completed_actions and self.session.rendered:
            return ReActDecision(
                thought="All planned revisions rendered; comparing candidate version against base version before accepting.",
                action="compare_video_versions",
                arguments={"base_version": self.session.base_version, "candidate_version": self.session.target_version},
            )

        last = self.session.comparisons[-1].model_dump() if self.session.comparisons else {}
        if blocked_ids:
            return ReActDecision(
                thought="A planned action failed or was rejected by the quality gate; stopping without retrying rejected actions.",
                final={"comparison": last, "errors": self.session.errors, "failed_actions": self.session.failed_actions},
            )
        return ReActDecision(
            thought="Revision sequence complete; returning structured comparison and stopping.",
            final={"comparison": last, "errors": self.session.errors},
        )

    def _record_step_failures(self, state: ReActState) -> None:
        for step in state.steps:
            if not step.action:
                continue
            if step.status == "error" or "rejected_by_quality_gate" in step.observation:
                self.session.failed_actions.setdefault(step.action, step.observation[:300])

    @staticmethod
    def _args_for(action) -> dict[str, Any]:
        if action.action_type in ("review_facts", "revise_script_beat", "revise_visual_prompt"):
            return {"beat_indices": action.beat_indices or [0], "instruction": action.instruction}
        if action.action_type in ("regenerate_scene", "regenerate_voiceover"):
            return {"beat_indices": action.beat_indices}
        if action.action_type == "adjust_motion_profile":
            return {"motion_profile": "dynamic", "transition": "cut"}
        if action.action_type == "render_video":
            return {}
        return {"beat_indices": action.beat_indices or [0], "instruction": action.instruction}


class RevisionController:
    def __init__(
        self,
        settings: Settings | None = None,
        policy: CreativePolicy | None = None,
        analyzer: VideoAnalyzer | None = None,
        critic: CreativeCritic | None = None,
        planner: ImprovementPlanner | None = None,
        version_evaluator: VersionEvaluator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_policy(self.settings.creative_policy_path)
        self.analyzer = analyzer or VideoAnalyzer(self.settings, self.policy)
        self.critic = critic or CreativeCritic(self.settings, self.policy)
        self.planner = planner or ImprovementPlanner(self.settings, self.policy)
        self.version_evaluator = version_evaluator or VersionEvaluator(self.settings, self.policy)
        self.quality_agent = QualityAgent(self.settings)
        self.production_agent = ProductionAgent(self.settings)
        self.llm = LLMClient(self.settings)

    async def evaluate_existing(self, video_path: Path, version: int = 1, work_dir: Path | None = None) -> tuple[VideoAnalysisReport, CreativeEvaluation]:
        report = await self.analyzer.analyze(video_path, work_dir=work_dir)
        evaluation = await self.critic.evaluate(report, version=version)
        return report, evaluation

    async def improve(
        self,
        run_dir: Path,
        video_path: Path | None = None,
        max_attempts: int | None = None,
        memory_context: str | None = None,
    ) -> dict[str, Any]:
        run_dir = Path(run_dir).resolve()
        start_version, start_dir = self._resolve_start_version(run_dir, video_path)
        video_path = Path(video_path).resolve() if video_path else (start_dir / "final.mp4")
        max_attempts = self.policy.max_revision_attempts if max_attempts is None else max(0, min(5, max_attempts))

        lesson_path = start_dir / "lesson.json"
        if not lesson_path.exists():
            lesson_path = run_dir / "lesson.json"
        base_lesson = LessonPackage.model_validate_json(lesson_path.read_text(encoding="utf-8"))
        brief = self._load_json(start_dir / "research_brief.json", ResearchBrief) or self._load_json(run_dir / "research_brief.json", ResearchBrief)
        audience = self._load_json(start_dir / "audience_assessment.json", AudienceAssessment) or self._load_json(run_dir / "audience_assessment.json", AudienceAssessment)

        base_report, current_eval = await self.evaluate_existing(
            video_path, version=start_version, work_dir=start_dir / "creative_analysis"
        )
        reports: dict[int, VideoAnalysisReport] = {start_version: base_report}
        evaluations: dict[int, CreativeEvaluation] = {start_version: current_eval}
        comparisons: list[VersionComparison] = []
        best_version = start_version
        next_version = self._next_version_number(run_dir)
        history: list[dict[str, Any]] = []
        stop_reason = "approved_at_start"

        for attempt in range(1, max_attempts + 1):
            if current_eval.policy_outcome != CreativeOutcome.NEEDS_REVISION:
                stop_reason = "creative_policy_satisfied"
                break
            if time.monotonic() - (history[0]["started_at"] if history else time.monotonic()) > self.policy.revision_wall_clock_seconds:
                stop_reason = "wall_clock_deadline_reached"
                break

            tts_available = bool(
                (self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id)
                or self.settings.openai_api_key
            )
            plan = self.planner.create_plan(current_eval, lesson=base_lesson, tts_available=tts_available)
            plan.base_version = best_version
            plan.target_version = next_version
            executable = [a for a in plan.actions if a.action_type != "render_video"]
            if not executable:
                stop_reason = "no_executable_actions_without_paid_services"
                break

            if memory_context:
                plan.expected_improvements.insert(0, f"Memory guidance applied: {memory_context[:300]}")

            target_version = next_version
            next_version += 1
            version_dir = run_dir / "versions" / f"v{target_version}"
            version_dir.mkdir(parents=True, exist_ok=False)
            (version_dir / "revision_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

            base_dir = self._version_dir(run_dir, best_version)
            asset_graph = AssetGraph.from_lesson(
                video_id=current_eval.video_id,
                lesson=base_lesson,
                run_dir=base_dir,
                version=best_version,
            )
            for action in plan.actions:
                if action.action_type == "adjust_motion_profile":
                    asset_graph.invalidate(["motion_profile"])
                elif action.action_type in ("revise_script_beat", "revise_visual_prompt", "regenerate_scene", "regenerate_voiceover"):
                    for b in action.beat_indices:
                        prefix = {
                            "revise_script_beat": "script:beat",
                            "revise_visual_prompt": "visual_prompt:beat",
                            "regenerate_scene": "visual_prompt:beat",
                            "regenerate_voiceover": "audio:scene",
                        }[action.action_type]
                        asset_graph.invalidate([f"{prefix}_{b:02d}"])
                elif action.action_type == "review_facts":
                    for b in action.beat_indices:
                        asset_graph.invalidate([f"script:beat_{b:02d}"])

            session = RevisionSession(
                run_dir=base_dir,
                project_run_dir=run_dir,
                base_version=best_version,
                target_version=target_version,
                version_dir=version_dir,
                base_lesson=base_lesson,
                lesson=base_lesson.model_copy(deep=True),
                plan=plan,
                asset_graph=asset_graph,
                brief=brief,
                audience=audience,
                base_evaluation=current_eval,
                reports=reports,
                evaluations=evaluations,
                comparisons=comparisons,
            )

            registry = self._build_registry(session)
            engine = ReActEngine(
                registry=registry,
                settings=self.settings,
                policy=RevisionPolicy(plan, session),
                max_iterations=min(10, len(plan.actions) + 3),
                system_template=REVISION_REACT_SYSTEM_TEMPLATE,
            )
            state = await engine.run(
                agent_name="creative_revision_controller",
                task=f"Improve {video_path.name} according to RevisionPlan {plan.plan_id} without altering verified facts.",
                initial_artifacts={"video_path": str(video_path), "plan_id": plan.plan_id},
            )

            comp = session.comparisons[-1] if session.comparisons else None
            attempt_record = {
                "attempt": attempt,
                "base_version": best_version,
                "target_version": target_version,
                "started_at": time.monotonic(),
                "react_stop_reason": state.stop_reason,
                "react_iterations": state.iterations,
                "regenerated_scenes": session.regenerated_scene_count,
                "reused_scene_images": sorted(
                    set(range(len(base_lesson.beats))) - set(session.generated_scene_paths.keys())
                ),
                "errors": session.errors,
                "comparison": comp.model_dump() if comp else None,
                "version_dir": str(version_dir),
            }
            history.append(attempt_record)

            if comp and comp.accepted:
                best_version = target_version
                base_lesson = session.lesson
                current_eval = evaluations[target_version]
                video_path = Path(reports[target_version].video_path)
                if current_eval.policy_outcome in (CreativeOutcome.APPROVED, CreativeOutcome.HUMAN_REVIEW_REQUIRED):
                    stop_reason = f"stopped_after_acceptance:{comp.stop_reason}"
                    break
            else:
                stop_reason = comp.stop_reason if comp else f"revision_failed:{state.stop_reason}"
                break
        else:
            stop_reason = "max_revision_attempts_reached"

        best_eval = evaluations[best_version]
        final_creative_status = best_eval.policy_outcome.value
        if final_creative_status == CreativeOutcome.NEEDS_REVISION.value:
            final_creative_status = CreativeOutcome.HUMAN_REVIEW_REQUIRED.value

        result = {
            "video_id": best_eval.video_id,
            "run_dir": str(run_dir),
            "base_version": start_version,
            "best_version": best_version,
            "best_video_path": reports[best_version].video_path,
            "best_evaluation": best_eval.model_dump(),
            "creative_status": final_creative_status,
            "publish_status": "pending_human_approval",
            "stop_reason": stop_reason,
            "comparisons": [c.model_dump() for c in comparisons],
            "history": history,
        }
        (run_dir / "creative_revision_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    @staticmethod
    def _version_dir(run_dir: Path, version: int) -> Path:
        return run_dir if version == 1 else run_dir / "versions" / f"v{version}"

    @staticmethod
    def _next_version_number(run_dir: Path) -> int:
        existing = [1]
        versions_root = run_dir / "versions"
        if versions_root.exists():
            for child in versions_root.iterdir():
                if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
                    existing.append(int(child.name[1:]))
        return max(existing) + 1

    def _resolve_start_version(self, run_dir: Path, video_path: Path | None) -> tuple[int, Path]:
        if video_path is not None:
            resolved = Path(video_path).resolve()
            for candidate in sorted((run_dir / "versions").glob("v*") if (run_dir / "versions").exists() else []):
                if candidate.is_dir() and candidate.name[1:].isdigit() and resolved == (candidate / "final.mp4").resolve():
                    return int(candidate.name[1:]), candidate
            return 1, run_dir
        result_file = run_dir / "creative_revision_result.json"
        if result_file.exists():
            try:
                prior = json.loads(result_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prior = None
            if isinstance(prior, dict):
                bv = prior.get("best_version")
                bpath = prior.get("best_video_path")
                if isinstance(bv, int) and bv > 1 and bpath and Path(bpath).exists():
                    return bv, self._version_dir(run_dir, bv)
        return 1, run_dir

    def _build_registry(self, session: RevisionSession) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register("analyze_video", "Inspect rendered MP4 frames, scenes, motion, blanks, and audio.", AnalyzeVideoArgs, self._tool_analyze(session), timeout_seconds=120.0)
        registry.register("evaluate_creative_quality", "Score a rendered video across the 13-dimension creative rubric.", EvaluateCreativeArgs, self._tool_evaluate(session), timeout_seconds=60.0)
        registry.register("create_revision_plan", "Create a minimal, dependency-aware revision plan from an evaluation.", CreateRevisionPlanArgs, self._tool_plan(session))
        registry.register("revise_script_beat", "Rewrite selected script beats and re-verify facts with QualityAgent.", ReviseScriptBeatArgs, self._tool_revise_script(session), timeout_seconds=120.0)
        registry.register("revise_visual_prompt", "Rewrite selected visual prompts while preserving Sensei identity and length limits.", ReviseVisualPromptArgs, self._tool_revise_prompt(session), timeout_seconds=120.0)
        registry.register("regenerate_scene", "Regenerate only the specified scene images.", RegenerateSceneArgs, self._tool_regenerate_scene(session), timeout_seconds=240.0)
        registry.register("regenerate_voiceover", "Regenerate narration only for changed or damaged beats.", RegenerateVoiceoverArgs, self._tool_regenerate_voiceover(session), timeout_seconds=180.0)
        registry.register("adjust_motion_profile", "Update camera motion continuity and cut/fade transitions.", AdjustMotionProfileArgs, self._tool_adjust_motion(session))
        registry.register("render_video", "Reassemble the video reusing all valid unchanged assets.", RenderVideoArgs, self._tool_render(session), timeout_seconds=240.0)
        registry.register("compare_video_versions", "Compare base and candidate versions with factual/technical regression gates.", CompareVersionsArgs, self._tool_compare(session))
        return registry

    def _resolve_allowed_video_path(self, raw_path: str, session: RevisionSession) -> Path:
        candidate = Path(raw_path).expanduser()
        resolved = candidate.resolve() if candidate.is_absolute() else (session.project_run_dir / candidate).resolve()
        allowed_roots = (
            session.project_run_dir.resolve(),
            session.run_dir.resolve(),
            session.version_dir.resolve(),
            self.settings.output_dir.resolve(),
        )
        if not any(resolved == root or root in resolved.parents for root in allowed_roots):
            raise ValueError(f"video_path '{raw_path}' is outside allowed run/output directories")
        return resolved

    def _tool_analyze(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            path = self._resolve_allowed_video_path(args["video_path"], session)
            version = session.base_version if path == (session.run_dir / "final.mp4").resolve() else session.target_version
            report = await self.analyzer.analyze(path, work_dir=session.version_dir / "analysis")
            session.reports[version] = report
            return {"analysis_id": report.analysis_id, "duration": report.duration_seconds, "scenes": len(report.scenes), "frozen_seconds": sum(f.duration_seconds for f in report.frozen_intervals)}
        return handler

    def _tool_evaluate(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            path = self._resolve_allowed_video_path(args["video_path"], session)
            report = await self.analyzer.analyze(path, work_dir=session.version_dir / "analysis")
            ev = await self.critic.evaluate(report, lesson=session.lesson, quality=session.qualities.get(args["version"]), brief=session.brief, version=args["version"])
            session.reports[args["version"]] = report
            session.evaluations[args["version"]] = ev
            return {"evaluation_id": ev.evaluation_id, "overall_score": ev.overall_score, "outcome": ev.policy_outcome.value, "weaknesses": len(ev.weaknesses)}
        return handler

    def _tool_plan(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            return {"plan_id": session.plan.plan_id, "actions": [a.action_type for a in session.plan.actions]}
        return handler

    def _tool_revise_script(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            if session.base_evaluation is None:
                return {"error": "missing_base_evaluation"}
            candidate_lesson = session.lesson.model_copy(deep=True)
            revised: list[int] = []
            for idx in args["beat_indices"]:
                if idx < 0 or idx >= len(candidate_lesson.beats):
                    session.errors.append(f"Invalid beat index {idx}")
                    continue
                old_beat = candidate_lesson.beats[idx]
                new_beat = await self._revise_single_beat(session, idx, old_beat, args["instruction"])
                candidate_lesson.beats[idx] = new_beat
                revised.append(idx)

            quality_report: QualityReport | None = None
            if session.brief is not None and revised:
                graph = EvidenceGraph.from_research_brief(session.brief)
                base_unsupported = set(session.base_evaluation.factual_integrity.get("unsupported_sentences", []))
                candidate_unsupported: list[str] = []
                for idx in revised:
                    beat = candidate_lesson.beats[idx]
                    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", beat.narration.strip()) if s.strip()]
                    for sentence in sentences:
                        if not graph.verify_statement(sentence, beat_type=beat.beat_type.value).supported:
                            candidate_unsupported.append(sentence)
                introduced = sorted(set(candidate_unsupported) - base_unsupported)
                if introduced:
                    msg = f"Revised beat(s) {revised} introduced unsupported statements; script edit rejected"
                    session.errors.append(msg)
                    session.failed_actions["revise_script_beat"] = msg
                    return {
                        "status": "rejected_by_quality_gate",
                        "summary": f"rejected_by_quality_gate: {msg}",
                        "unsupported_sentences": introduced[:4],
                    }

            session.lesson = candidate_lesson
            for idx in revised:
                session.asset_graph.invalidate([f"script:beat_{idx:02d}"])

            if session.brief is not None:
                duration = session.lesson.target_duration_seconds or max(15, min(90, round(sum(b.duration_seconds for b in session.lesson.beats))))
                quality_report = await self.quality_agent.evaluate(session.lesson, session.brief, duration, exclude_dir=session.run_dir)
                session.qualities[session.target_version] = quality_report

            (session.version_dir / "lesson.json").write_text(session.lesson.model_dump_json(indent=2), encoding="utf-8")
            if quality_report is not None:
                (session.version_dir / "quality_report_0.json").write_text(quality_report.model_dump_json(indent=2), encoding="utf-8")
            self._mark_action_complete(session, "revise_script_beat")
            return {
                "status": "revised",
                "beat_indices": revised,
                "fact_check_score": quality_report.fact_check_score if quality_report else None,
                "quality_approved": quality_report.approved if quality_report else None,
                "pre_existing_issues": [i for i in (quality_report.issues if quality_report else []) if "Unsupported" in i][:4],
            }
        return handler

    def _tool_revise_prompt(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            revised: list[int] = []
            for idx in args["beat_indices"]:
                if idx < 0 or idx >= len(session.lesson.beats):
                    continue
                beat = session.lesson.beats[idx]
                prompt = await self._revise_single_prompt(session, idx, beat, args["instruction"])
                session.lesson.beats[idx] = beat.model_copy(update={"visual_prompt": normalize_visual_prompt(prompt)})
                session.asset_graph.invalidate([f"visual_prompt:beat_{idx:02d}"])
                revised.append(idx)
            self._mark_action_complete(session, "revise_visual_prompt")
            return {"status": "revised", "beat_indices": revised, "max_prompt_len": max((len(session.lesson.beats[i].visual_prompt) for i in revised), default=0)}
        return handler

    def _tool_regenerate_scene(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            beats_dir = session.version_dir / "frames"
            beats_dir.mkdir(parents=True, exist_ok=True)
            generated: list[int] = []
            for idx in args["beat_indices"]:
                if idx < 0 or idx >= len(session.lesson.beats):
                    continue
                if idx not in session.generated_scene_paths and session.regenerated_scene_count >= self.policy.max_scene_regenerations:
                    session.errors.append(f"Scene regeneration budget ({self.policy.max_scene_regenerations}) exhausted at beat {idx}")
                    break
                single_lesson = session.lesson.model_copy(update={"beats": [session.lesson.beats[idx]]})
                scene_briefs = await self.production_agent.art_director.direct_scenes(single_lesson)
                scene_seed = (hash_text(f"{session.plan.plan_id}:{idx}:{session.lesson.beats[idx].visual_prompt}")[:8])
                seed_int = int(scene_seed, 16) % 1_000_000
                plate = await self.production_agent.image_service.generate_base_plate(
                    scene_briefs[0], beats_dir / f"scene_{idx}", seed=seed_int
                )
                out_img = beats_dir / f"scene_{idx}.png"
                self.production_agent._save_scene_image(plate.image, scene_briefs[0], out_img)
                session.generated_scene_paths[idx] = out_img
                session.regenerated_scene_count += 1
                session.asset_graph.invalidate([f"image:scene_{idx:02d}"])
                generated.append(idx)
            self._mark_action_complete(session, "regenerate_scene")
            return {"status": "generated", "beat_indices": generated, "total_regenerated": session.regenerated_scene_count}
        return handler

    def _tool_regenerate_voiceover(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            has_tts = bool((self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id) or self.settings.openai_api_key)
            if not has_tts:
                return {"status": "skipped", "reason": "no_tts_provider_configured"}
            reuse = {
                idx: Path(node.path)
                for idx in range(len(session.lesson.beats))
                if idx not in args["beat_indices"]
                for key in (f"audio:scene_{idx:02d}",)
                if session.asset_graph.is_reusable(key)
                for node in [session.asset_graph.nodes[key]]
                if node.path
            }
            tts_result = await self.production_agent.tts.synthesize_storyboard(
                session.lesson.to_storyboard(), session.version_dir, reuse=reuse
            )
            for idx, p in enumerate(tts_result.scene_audio_paths):
                if idx not in reuse:
                    session.generated_audio_paths[idx] = p
                    session.asset_graph.invalidate([f"audio:scene_{idx:02d}"])
            self._mark_action_complete(session, "regenerate_voiceover")
            return {"status": "synthesized", "provider": tts_result.provider, "regenerated": [i for i in range(len(tts_result.scene_audio_paths)) if i not in reuse], "reused": sorted(reuse)}
        return handler

    def _tool_adjust_motion(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            session.motion_profile = args["motion_profile"]
            session.transition = args["transition"]
            session.asset_graph.invalidate(["motion_profile"])
            self._mark_action_complete(session, "adjust_motion_profile")
            return {"status": "updated", "motion_profile": session.motion_profile, "transition": session.transition}
        return handler

    def _tool_render(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            if session.base_evaluation is None:
                return {"error": "missing_base_evaluation"}
            base_dir = session.run_dir
            vdir = session.version_dir
            if (base_dir / "tiktok_lesson.png").exists() and not (vdir / "tiktok_lesson.png").exists():
                shutil.copy2(base_dir / "tiktok_lesson.png", vdir / "tiktok_lesson.png")
            if (base_dir / "frames" / "layout_manifest.json").exists():
                (vdir / "frames").mkdir(parents=True, exist_ok=True)
                shutil.copy2(base_dir / "frames" / "layout_manifest.json", vdir / "frames" / "layout_manifest.json")
            for name in ("research_brief.json", "audience_assessment.json"):
                if not (vdir / name).exists():
                    for src_dir in (base_dir, session.project_run_dir):
                        if (src_dir / name).exists():
                            shutil.copy2(src_dir / name, vdir / name)
                            break
            (vdir / "lesson.json").write_text(session.lesson.model_dump_json(indent=2), encoding="utf-8")

            reuse_images: dict[int, Path] = {}
            reuse_audio: dict[int, Path] = {}
            reuse_segments: dict[int, Path] = {}
            for idx in range(len(session.lesson.beats)):
                img_key = f"image:scene_{idx:02d}"
                if idx not in session.generated_scene_paths and session.asset_graph.is_reusable(img_key):
                    p = session.asset_graph.nodes[img_key].path
                    if p:
                        reuse_images[idx] = Path(p)
                aud_key = f"audio:scene_{idx:02d}"
                script_changed = f"script:beat_{idx:02d}" in session.asset_graph.invalidated
                if idx not in session.generated_audio_paths and not script_changed and session.asset_graph.is_reusable(aud_key):
                    p = session.asset_graph.nodes[aud_key].path
                    if p and Path(p).exists():
                        reuse_audio[idx] = Path(p)
                seg_key = f"segment:scene_{idx:02d}"
                if session.asset_graph.is_reusable(seg_key):
                    p = session.asset_graph.nodes[seg_key].path
                    if p and Path(p).exists():
                        reuse_segments[idx] = Path(p)

            illustrate_scenes = bool(
                reuse_images
                or session.generated_scene_paths
                or any((base_dir / "frames").glob("scene_*.png"))
            )
            prod = await self.production_agent.produce(
                session.lesson,
                vdir,
                seed=None,
                illustrate_scenes=illustrate_scenes,
                reuse_scene_images=reuse_images,
                reuse_scene_audio=reuse_audio,
                reuse_segments=reuse_segments,
                render_work_dir=vdir / "frames" / "video",
                video_filename="final.mp4",
                skip_poster=True,
                transition=session.transition,
                motion_profile=session.motion_profile,
            )
            (vdir / "production_result.json").write_text(prod.model_dump_json(indent=2), encoding="utf-8")
            (vdir / "storyboard.json").write_text(session.lesson.to_storyboard().model_dump_json(indent=2), encoding="utf-8")
            report = await self.analyzer.analyze(Path(prod.video_path), work_dir=vdir / "creative_analysis")
            ev = await self.critic.evaluate(
                report,
                lesson=session.lesson,
                quality=session.qualities.get(session.target_version),
                brief=session.brief,
                audience=session.audience,
                version=session.target_version,
            )
            session.reports[session.target_version] = report
            session.evaluations[session.target_version] = ev
            (vdir / "creative_evaluation.json").write_text(ev.model_dump_json(indent=2), encoding="utf-8")
            session.rendered = True
            self._mark_action_complete(session, "render_video")
            return {
                "status": "rendered",
                "video_path": prod.video_path,
                "overall_score": ev.overall_score,
                "outcome": ev.policy_outcome.value,
                "reused_images": sorted(reuse_images),
                "reused_audio": sorted(reuse_audio),
                "reused_segments": sorted(reuse_segments),
            }
        return handler

    def _tool_compare(self, session: RevisionSession):
        async def handler(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
            bv, cv = args["base_version"], args["candidate_version"]
            if bv not in session.reports or cv not in session.reports:
                return {"error": "missing_version_reports", "available": sorted(session.reports)}
            if bv not in session.evaluations or cv not in session.evaluations:
                return {"error": "missing_version_evaluations"}
            comp = self.version_evaluator.compare(
                session.reports[bv],
                session.evaluations[bv],
                session.reports[cv],
                session.evaluations[cv],
                candidate_quality=session.qualities.get(cv),
            )
            session.comparisons.append(comp)
            session.completed_actions.add("compare")
            (session.version_dir / "version_comparison.json").write_text(comp.model_dump_json(indent=2), encoding="utf-8")
            return comp.model_dump()
        return handler

    async def _revise_single_beat(self, session: RevisionSession, idx: int, beat: LessonBeat, instruction: str) -> LessonBeat:
        if self.llm.available:
            try:
                claims = [c.claim for c in session.brief.verified_claims] if session.brief else []
                prompt = (
                    f"Revision instruction: {instruction}\n"
                    f"Beat type: {beat.beat_type.value}\nVerified claims allowed: {claims}\n"
                    f"Original beat JSON:\n{beat.model_dump_json(indent=2)}\n"
                    "Rewrite only this beat. Keep narration natural, <=45 words, visual_prompt <=480 chars."
                )
                return await self.llm.complete_json(
                    LessonBeat,
                    "You are the ScriptAgent revising one beat of a Sensei TikTok script. Use only verified claims.",
                    prompt,
                    temperature=0.4,
                    max_tokens=700,
                    preprocess=lambda d: {**d, "visual_prompt": normalize_visual_prompt(d["visual_prompt"])} if isinstance(d.get("visual_prompt"), str) else d,
                )
            except Exception as exc:
                self.llm.offline_fallback(f"RevisionController (beat {idx + 1})", exc)
        return self._offline_revise_beat(session, idx, beat, instruction)

    def _offline_revise_beat(self, session: RevisionSession, idx: int, beat: LessonBeat, instruction: str) -> LessonBeat:
        low = instruction.lower()
        narration = beat.narration.strip()
        caption = beat.caption.strip()
        words = narration.split()

        for opener in ("hey everyone,", "hey everyone", "hi guys,", "hi guys", "welcome back,", "welcome back", "in this video,", "today we are going to", "today we're going to"):
            if narration.lower().startswith(opener):
                narration = narration[len(opener):].strip()
                if narration:
                    narration = narration[0].upper() + narration[1:]
                words = narration.split()

        if any(c in narration.lower() for c in BANNED_CLICHES) or "hook" in low or beat.beat_type.value == "hook":
            candidate = (
                (session.audience.suggested_hook if session.audience else None)
                or (session.brief.suggested_hook if session.brief else None)
                or session.lesson.poster_hook
            )
            if candidate:
                narration = self._tighten_sentence(candidate, 13)
                caption = self._tighten_sentence(candidate, 10).rstrip("?.")

        if "unsupported" in low or "numeric" in low or "claim" in low:
            if session.brief and session.brief.verified_claims:
                claim = session.brief.verified_claims[min(idx, len(session.brief.verified_claims) - 1)].claim
                narration = self._tighten_sentence(claim, 24)
            else:
                narration = re.sub(r"\b\d+(?:\.\d+)?%?\b", "many", narration)

        if "payoff" in low or "closing" in low or "ending" in low or beat.beat_type.value == "takeaway":
            takeaway = session.lesson.poster_takeaway.strip().rstrip(".")
            narration = f"{takeaway}. Follow for the next lesson."
            caption = self._tighten_sentence(takeaway, 10)

        if "repeat" in low or "overlap" in low or "jargon" in low:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", narration) if s.strip()]
            if len(sentences) > 1:
                narration = sentences[0]
            for step in session.lesson.diagram_steps:
                if step.lower() not in narration.lower() and len(narration.split()) < 24:
                    narration = f"{narration.rstrip('.')} — think of it as: {step.lower()}."
                    break

        narration = self._tighten_sentence(narration, 45) if len(narration.split()) > 45 else narration
        if len(narration) < 5:
            narration = beat.narration
        if len(caption) < 2 or len(caption.split()) > 12:
            caption = self._tighten_sentence(beat.caption, 10)

        duration = max(2.0, min(30.0, round(len(narration.split()) / 2.25 + 0.6, 1)))
        return beat.model_copy(
            update={
                "narration": narration,
                "caption": caption[:160],
                "duration_seconds": duration,
            }
        )

    async def _revise_single_prompt(self, session: RevisionSession, idx: int, beat: LessonBeat, instruction: str) -> str:
        if self.llm.available:
            try:
                prompt = (
                    f"Revision instruction: {instruction}\nBeat type: {beat.beat_type.value}\n"
                    f"Narration: {beat.narration}\nOriginal prompt: {beat.visual_prompt}\n"
                    "Write one distinct cinematic anime VisualBrief JSON. Keep prompt under 450 characters."
                )
                brief = await self.llm.complete_json(
                    VisualBrief,
                    "You are the LessonArtDirector revising one scene prompt for the Sensei anime channel.",
                    prompt,
                    temperature=0.6,
                    max_tokens=600,
                )
                return normalize_visual_prompt(brief.prompt)
            except Exception as exc:
                self.llm.offline_fallback(f"RevisionController (scene prompt {idx + 1})", exc)
        return self._offline_revise_prompt(idx, beat, instruction)

    @staticmethod
    def _offline_revise_prompt(idx: int, beat: LessonBeat, instruction: str) -> str:
        angles = [
            "dramatic low-angle close-up, glowing crimson question rune reflected in sharp eyes, night dojo",
            "wide cinematic shot from behind, unrolling a long glowing scroll across a dark wooden floor, amber lanterns",
            "over-the-shoulder close-up, hands assembling a luminous mechanical puzzle on a stone table, teal and amber rim light",
            "high-angle dynamic shot, stepping through a shattered ring of floating paper talismans, volumetric dawn light",
            "extreme close-up of a single glowing chess piece placed on a dark board, crimson backlight",
            "sweeping wide shot on a cliff at sunrise, holding a glowing compass toward a vast horizon, warm gold and slate",
        ]
        low = (instruction + " " + beat.narration).lower()
        if any(k in low for k in ("time", "hour", "clock", "procrastinat", "delay")):
            metaphor = "holding a cracking hourglass with glowing sand suspended in mid-air"
        elif any(k in low for k in ("brain", "mind", "habit", "memory", "learn")):
            metaphor = "tracing a glowing neural constellation map floating above an open palm"
        elif any(k in low for k in ("ai", "model", "context", "token", "computer")):
            metaphor = "inspecting a translucent cube of streaming light runes with a brass magnifying lens"
        elif any(k in low for k in ("star", "space", "universe", "science", "atom")):
            metaphor = "holding a brass astrolabe beneath swirling nebula light"
        else:
            metaphor = "forging a glowing blade of light on an anvil in a dark dojo"
        angle = angles[idx % len(angles)]
        raw = f"{COMPACT_CHARACTER_ANCHOR}, {metaphor}, {angle}, {COMPACT_STYLE_ANCHOR}, no text, no letters, no watermark, no border"
        return normalize_visual_prompt(raw)

    @staticmethod
    def _tighten_sentence(text: str, max_words: int) -> str:
        clean = re.sub(r"\s+", " ", text.strip())
        words = clean.split()
        if len(words) <= max_words:
            if not clean.endswith((".", "?", "!")):
                clean += "?"
            return clean
        cut = " ".join(words[:max_words]).rstrip(",;:")
        return cut + ("?" if "?" in clean else ".")

    @staticmethod
    def _mark_action_complete(session: RevisionSession, action_type: str) -> None:
        for action in session.plan.actions:
            if action.action_type == action_type:
                session.completed_actions.add(action.action_id)

    @staticmethod
    def _load_json(path: Path, model_cls: type):
        if not path.exists():
            return None
        try:
            return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None
