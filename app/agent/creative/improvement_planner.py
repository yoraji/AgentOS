from datetime import datetime, timezone

from app.agent.creative.models import (
    CreativeEvaluation,
    CreativePolicy,
    CreativeWeakness,
    OwnerComponent,
    PlannedAction,
    RevisionPlan,
    WeaknessSeverity,
)
from app.agent.creative.policy import load_policy
from app.config import Settings, get_settings
from app.schemas import LessonPackage

IMAGE_COST_OPENAI = 0.04
TTS_COST_PER_1K_CHARS = 0.015
LLM_CALL_COST = 0.002


class ImprovementPlanner:
    def __init__(self, settings: Settings | None = None, policy: CreativePolicy | None = None) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_policy(self.settings.creative_policy_path)

    def create_plan(
        self,
        evaluation: CreativeEvaluation,
        lesson: LessonPackage | None = None,
        tts_available: bool | None = None,
        image_regen_available: bool = True,
    ) -> RevisionPlan:
        if tts_available is None:
            tts_available = bool(
                (self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id)
                or self.settings.openai_api_key
            )
        image_cost = IMAGE_COST_OPENAI if self.settings.openai_api_key else 0.0

        by_id = {w.weakness_id: w for w in evaluation.weaknesses}
        actions: list[PlannedAction] = []
        invalidated: set[str] = set()
        notes: list[str] = []

        def add_action(
            action_type: str,
            owner: OwnerComponent,
            beats: list[int],
            instruction: str,
            problem: str,
            benefit: str,
            weakness_ids: list[str],
            depends_on: list[str],
            cost: float = 0.0,
        ) -> str:
            action_id = f"act-{len(actions) + 1:02d}"
            prio = 3
            for wid in weakness_ids:
                sev = by_id[wid].severity if wid in by_id else WeaknessSeverity.MINOR
                if sev == WeaknessSeverity.CRITICAL:
                    prio = 1
                    break
                if sev == WeaknessSeverity.MAJOR:
                    prio = min(prio, 2)
            actions.append(
                PlannedAction(
                    action_id=action_id,
                    action_type=action_type,
                    owner_component=owner,
                    beat_indices=sorted(set(beats)),
                    instruction=instruction,
                    problem=problem,
                    expected_benefit=benefit,
                    estimated_cost_usd=round(cost, 4),
                    addresses_weakness_ids=weakness_ids,
                    depends_on=depends_on,
                    priority=prio,
                )
            )
            return action_id

        fact_ws = [w for w in evaluation.weaknesses if w.owner_component == OwnerComponent.RESEARCH_AGENT]
        script_ws = [
            w for w in evaluation.weaknesses
            if w.owner_component == OwnerComponent.SCRIPT_AGENT and w.dimension != "visual_variation"
        ]
        repeat_ws = [
            w for w in evaluation.weaknesses
            if w.dimension == "visual_variation" and w.owner_component == OwnerComponent.SCRIPT_AGENT
        ]
        prompt_ws = [
            w for w in evaluation.weaknesses
            if w.owner_component in (OwnerComponent.PRODUCTION_AGENT, OwnerComponent.SCRIPT_AGENT)
            and w.dimension in ("visual_variation", "visual_quality", "brand_consistency", "story_progression")
            and w not in fact_ws
        ]
        motion_ws = [
            w for w in evaluation.weaknesses
            if w.owner_component == OwnerComponent.RENDERER
            and w.dimension in ("retention_structure", "visual_quality", "first_second_impact")
        ]
        audio_ws = [w for w in evaluation.weaknesses if w.owner_component == OwnerComponent.TTS_SERVICE]

        fact_act: str | None = None
        if "unsupported_claim" in evaluation.critical_issues or fact_ws:
            targets = fact_ws or [w for w in evaluation.weaknesses if w.dimension == "script_quality"]
            beats = [w.scene_index for w in targets if w.scene_index is not None]
            fact_act = add_action(
                "review_facts",
                OwnerComponent.RESEARCH_AGENT,
                beats or [0],
                "Re-verify flagged statements against the Evidence Graph; remove or rewrite unsupported claims/numbers strictly to match verified_claims and limitations. Never add new unverified claims.",
                "; ".join(w.description for w in targets[:3]),
                "Restores factual integrity and removes unsupported claims without sensationalizing the script.",
                [w.weakness_id for w in targets],
                [],
            )
            for b in (beats or [0]):
                invalidated.add(f"script:beat_{b:02d}")

        script_beats: set[int] = set()
        script_ws_all = script_ws + repeat_ws
        if fact_act and not script_ws_all:
            for a in actions:
                if a.action_id == fact_act:
                    script_beats.update(a.beat_indices)
        for w in script_ws_all:
            if w.scene_index is not None:
                script_beats.add(w.scene_index)
            elif w.dimension in ("script_quality", "payoff") and lesson:
                if "closing" in w.description.lower() or "ending" in w.description.lower() or "clich" in w.description.lower():
                    script_beats.add(len(lesson.beats) - 1)
                else:
                    script_beats.update(range(len(lesson.beats)))
            elif w.scene_index is None and lesson:
                script_beats.update(range(len(lesson.beats)))
        if evaluation.hook_evaluation.get("opening_black_seconds", 0.0) > 0:
            pass

        script_act: str | None = None
        if script_beats:
            beat_list = sorted(script_beats)
            ws_for_script = [w for w in script_ws_all if w.scene_index in beat_list or w.scene_index is None]
            script_act = add_action(
                "revise_script_beat",
                OwnerComponent.SCRIPT_AGENT,
                beat_list,
                "Revise only the flagged beats: "
                + " | ".join(f"beat {w.scene_index}: {w.recommended_correction}" for w in ws_for_script[:4] if w.scene_index is not None)
                + (f" | {ws_for_script[0].recommended_correction}" if ws_for_script and all(w.scene_index is None for w in ws_for_script) else ""),
                "; ".join(w.description for w in ws_for_script[:3]),
                "Sharpens the hook/payoff and removes redundant or unsupported narration while preserving successful beats.",
                [w.weakness_id for w in ws_for_script],
                [fact_act] if fact_act else [],
                cost=LLM_CALL_COST if self.settings.active_llm_provider else 0.0,
            )
            for b in beat_list:
                invalidated.update({f"script:beat_{b:02d}", f"overlay:scene_{b:02d}", f"segment:scene_{b:02d}"})

        prompt_beats: set[int] = set()
        for w in prompt_ws:
            if w.scene_index is not None:
                prompt_beats.add(w.scene_index)
            elif lesson and w.dimension == "brand_consistency":
                prompt_beats.update(range(len(lesson.beats)))
        if script_act:
            revised_beats = actions[[a.action_id for a in actions].index(script_act)].beat_indices
            visual_script_beats = {
                w.scene_index
                for w in script_ws_all
                if w.scene_index is not None
                and (w.scene_index == 0 or "visual" in w.description.lower() or "metaphor" in w.description.lower())
            }
            prompt_beats.update(b for b in revised_beats if b in visual_script_beats)

        if prompt_beats and len(prompt_beats) > self.policy.max_scene_regenerations and lesson:
            ranked = sorted(
                prompt_beats,
                key=lambda b: max(
                    (
                        {WeaknessSeverity.CRITICAL: 3, WeaknessSeverity.MAJOR: 2, WeaknessSeverity.MINOR: 1}[w.severity]
                        for w in prompt_ws if w.scene_index == b
                    ),
                    default=1,
                ),
                reverse=True,
            )
            dropped = ranked[self.policy.max_scene_regenerations :]
            notes.append(f"Capped scene regeneration at {self.policy.max_scene_regenerations} beats; deferred beats {dropped}.")
            prompt_beats = set(ranked[: self.policy.max_scene_regenerations])

        visual_act: str | None = None
        ws_for_prompt: list[CreativeWeakness] = []
        if prompt_beats:
            ws_for_prompt = [w for w in prompt_ws if w.scene_index in prompt_beats or w.scene_index is None]
            visual_act = add_action(
                "revise_visual_prompt",
                OwnerComponent.PRODUCTION_AGENT,
                sorted(prompt_beats),
                "Rewrite visual prompts for flagged beats with distinct camera angles, visual metaphors matching the narration, and the Sensei cinematic anime identity: "
                + " | ".join(w.recommended_correction for w in ws_for_prompt[:4])[:600],
                "; ".join(w.description for w in ws_for_prompt[:3]),
                "Eliminates repeated compositions and aligns each scene's visual metaphor with its narration.",
                [w.weakness_id for w in ws_for_prompt],
                [x for x in (script_act,) if x],
            )
            for b in prompt_beats:
                invalidated.update({f"visual_prompt:beat_{b:02d}", f"image:scene_{b:02d}", f"segment:scene_{b:02d}"})

        scene_beats = set(prompt_beats)
        if scene_beats:
            deps = [x for x in (visual_act, script_act) if x]
            scene_prompt_details = []
            for w in ws_for_prompt:
                targets = [w.scene_index] if w.scene_index is not None else sorted(scene_beats)
                for b in targets:
                    scene_prompt_details.append(f"beat {b}: {w.recommended_correction}")
            add_action(
                "regenerate_scene",
                OwnerComponent.PRODUCTION_AGENT,
                sorted(scene_beats),
                f"Regenerate only scene images {sorted(scene_beats)}; keep all other scene plates untouched.",
                "Selected scenes have weak, mismatched, or repetitive visuals.",
                "Improves visual variety and story relevance without paying to regenerate unchanged scenes.",
                [w.weakness_id for w in prompt_ws if w.scene_index in scene_beats or w.scene_index is None],
                deps,
                cost=image_cost * len(scene_beats),
            )

        audio_beats: set[int] = set()
        full_audio_repair = False
        for w in audio_ws:
            if w.scene_index is not None:
                audio_beats.add(w.scene_index)
            else:
                full_audio_repair = True
        if script_act:
            audio_beats.update(actions[[a.action_id for a in actions].index(script_act)].beat_indices)
        if lesson and full_audio_repair:
            audio_beats.update(range(len(lesson.beats)))

        if audio_beats:
            if tts_available:
                ws_for_audio = [w for w in audio_ws if w.scene_index in audio_beats or w.scene_index is None]
                deps = [x for x in (script_act, fact_act) if x]
                add_action(
                    "regenerate_voiceover",
                    OwnerComponent.TTS_SERVICE,
                    sorted(audio_beats),
                    f"Regenerate narration audio for beats {sorted(audio_beats)} and normalize loudness to -16 LUFS without clipping.",
                    "; ".join(w.description for w in ws_for_audio[:3]) or "Narration changed in revised beats.",
                    "Restores clear, natural spoken narration synchronized with revised beats.",
                    [w.weakness_id for w in ws_for_audio] or [w.weakness_id for w in script_ws_all],
                    deps,
                    cost=0.0,
                )
                for b in audio_beats:
                    invalidated.update({f"audio:scene_{b:02d}", f"segment:scene_{b:02d}"})
            else:
                notes.append(
                    "Speech TTS unavailable (no ElevenLabs/OpenAI key): skipping voiceover regeneration so the ambient pad is not needlessly rebuilt. Human review required for spoken narration."
                )

        if motion_ws:
            ws_for_motion = [w for w in motion_ws if w.dimension != "visual_quality" or "dip" in w.description.lower() or "black" in w.description.lower()]
            if ws_for_motion:
                beats = sorted({w.scene_index for w in ws_for_motion if w.scene_index is not None})
                add_action(
                    "adjust_motion_profile",
                    OwnerComponent.RENDERER,
                    beats,
                    "Fix renderer motion and transitions: scale zoom span to full beat duration (no early zoom saturation), alternate push-in/pull-out per beat, and use clean cuts instead of per-segment fade-to-black.",
                    "; ".join(w.description for w in ws_for_motion[:3]),
                    "Removes frozen tails and transition black dips across the whole video without regenerating images or audio.",
                    [w.weakness_id for w in ws_for_motion],
                    [],
                )
                if beats:
                    for b in beats:
                        invalidated.add(f"segment:scene_{b:02d}")
                else:
                    invalidated.add("segment:*")

        upstream = [a.action_id for a in actions]
        if upstream:
            add_action(
                "render_video",
                OwnerComponent.RENDERER,
                [],
                "Reassemble final.mp4 from reused and regenerated segments, preserving unchanged scene assets.",
                "Upstream revisions require a new rendered video version.",
                "Produces the candidate version for side-by-side comparison against the base version.",
                [],
                upstream,
            )

        total_beats = len(lesson.beats) if lesson else max(4, max((w.scene_index + 1 for w in evaluation.weaknesses if w.scene_index is not None), default=0))
        preserved: list[str] = []
        for b in range(total_beats):
            for prefix in ("script:beat", "visual_prompt:beat", "image:scene", "audio:scene", "overlay:scene", "segment:scene"):
                key = f"{prefix}_{b:02d}"
                if key not in invalidated:
                    preserved.append(key)

        return RevisionPlan(
            plan_id=f"plan-{evaluation.video_id[:24]}-v{evaluation.version + 1}",
            video_id=evaluation.video_id,
            base_version=evaluation.version,
            target_version=evaluation.version + 1,
            actions=actions,
            invalidated_assets=sorted(invalidated),
            preserved_assets=preserved,
            expected_improvements=notes + [a.expected_benefit for a in actions if a.expected_benefit],
            created_at=datetime.now(timezone.utc).isoformat(),
        )
