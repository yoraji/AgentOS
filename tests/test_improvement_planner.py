import unittest
from datetime import datetime, timezone

from app.agent.creative import CreativeEvaluation, CreativeOutcome, CreativePolicy, CreativeWeakness, ObservationSource, OwnerComponent, WeaknessSeverity
from app.agent.creative.improvement_planner import ImprovementPlanner
from app.config import Settings
from tests.test_creative_critic import _lesson


def _eval(weaknesses: list[CreativeWeakness], critical: list[str] | None = None, score: float = 5.0) -> CreativeEvaluation:
    return CreativeEvaluation(
        video_id="vid-1",
        evaluation_id="eval-1",
        version=1,
        overall_score=score,
        dimension_scores={"hook_strength": 4.0},
        weaknesses=weaknesses,
        critical_issues=critical or [],
        evaluation_method="test",
        policy_outcome=CreativeOutcome.NEEDS_REVISION,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _w(wid: str, dim: str, owner: OwnerComponent, scene: int | None, sev: WeaknessSeverity = WeaknessSeverity.MAJOR, desc: str = "Static tail") -> CreativeWeakness:
    return CreativeWeakness(
        weakness_id=wid,
        dimension=dim,
        description=desc,
        severity=sev,
        start_seconds=float(scene or 0),
        end_seconds=float(scene or 0) + 2.0,
        scene_index=scene,
        beat_id=f"beat_{scene:02d}" if scene is not None else None,
        viewer_impact="Viewers disengage",
        recommended_correction=f"Fix {dim} on scene {scene}",
        owner_component=owner,
        source=ObservationSource.DETERMINISTIC,
    )


class ImprovementPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(openai_api_key=None, elevenlabs_api_key=None)
        self.planner = ImprovementPlanner(self.settings, CreativePolicy(max_scene_regenerations=2))

    def test_frozen_tail_only_invalidates_segments_preserves_images_and_audio(self) -> None:
        plan = self.planner.create_plan(
            _eval([_w("w-01", "retention_structure", OwnerComponent.RENDERER, None, desc="Static tail 4s")]),
            lesson=_lesson(),
        )
        types = [a.action_type for a in plan.actions]
        self.assertEqual(types, ["adjust_motion_profile", "render_video"])
        self.assertNotIn("regenerate_scene", types)
        self.assertNotIn("regenerate_voiceover", types)
        self.assertIn("image:scene_00", plan.preserved_assets)
        self.assertIn("audio:scene_01", plan.preserved_assets)
        self.assertEqual(plan.actions[-1].depends_on, ["act-01"])

    def test_weak_hook_revises_only_beat_zero_and_dependents(self) -> None:
        plan = self.planner.create_plan(
            _eval([_w("w-01", "hook_strength", OwnerComponent.SCRIPT_AGENT, 0, desc="Generic greeting opener")]),
            lesson=_lesson(),
        )
        types = [a.action_type for a in plan.actions]
        self.assertEqual(types, ["revise_script_beat", "revise_visual_prompt", "regenerate_scene", "render_video"])
        self.assertEqual(plan.actions[0].beat_indices, [0])
        self.assertEqual(plan.actions[2].beat_indices, [0])
        self.assertIn("script:beat_00", plan.invalidated_assets)
        self.assertIn("image:scene_00", plan.invalidated_assets)
        self.assertIn("image:scene_01", plan.preserved_assets)
        self.assertIn("audio:scene_01", plan.preserved_assets)
        self.assertIn("script:beat_03", plan.preserved_assets)

    def test_unsupported_claim_routes_to_research_before_script(self) -> None:
        plan = self.planner.create_plan(
            _eval(
                [_w("w-01", "script_quality", OwnerComponent.RESEARCH_AGENT, 1, WeaknessSeverity.CRITICAL, "Unsupported 97.3% claim")],
                critical=["unsupported_claim"],
            ),
            lesson=_lesson(),
        )
        self.assertEqual(plan.actions[0].action_type, "review_facts")
        self.assertEqual(plan.actions[0].priority, 1)
        self.assertEqual(plan.actions[1].action_type, "revise_script_beat")
        self.assertIn("act-01", plan.actions[1].depends_on)

    def test_missing_tts_key_skips_voiceover_regeneration_with_note(self) -> None:
        plan = self.planner.create_plan(
            _eval([_w("w-01", "audio_quality", OwnerComponent.TTS_SERVICE, None, WeaknessSeverity.CRITICAL, "No speech detected")], critical=["missing_narration"]),
            lesson=_lesson(),
            tts_available=False,
        )
        self.assertNotIn("regenerate_voiceover", [a.action_type for a in plan.actions])
        self.assertTrue(any("Speech TTS unavailable" in n for n in plan.expected_improvements))
        self.assertIn("audio:scene_00", plan.preserved_assets)

    def test_scene_regeneration_budget_cap(self) -> None:
        ws = [
            _w("w-01", "hook_strength", OwnerComponent.SCRIPT_AGENT, 0),
            _w("w-02", "visual_variation", OwnerComponent.PRODUCTION_AGENT, 1),
            _w("w-03", "visual_variation", OwnerComponent.PRODUCTION_AGENT, 2),
            _w("w-04", "payoff", OwnerComponent.SCRIPT_AGENT, 3),
        ]
        plan = self.planner.create_plan(_eval(ws), lesson=_lesson())
        regen = next(a for a in plan.actions if a.action_type == "regenerate_scene")
        self.assertEqual(len(regen.beat_indices), 2)
        self.assertTrue(any("Capped scene regeneration" in n for n in plan.expected_improvements))


if __name__ == "__main__":
    unittest.main()
