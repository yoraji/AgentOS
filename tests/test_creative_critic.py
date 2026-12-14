import asyncio
import tempfile
import unittest
from pathlib import Path

from app.agent.creative import CreativeOutcome, CreativePolicy, NullVisionBackend, VideoAnalyzer, WeaknessSeverity
from app.agent.creative.critic import CreativeCritic, DIMENSION_WEIGHTS
from app.agent.evidence_graph import EvidenceGraph
from app.config import Settings
from app.schemas import ClaimCheck, EvidenceMetrics, LessonBeat, LessonBeatType, LessonPackage, QualityReport, ResearchBrief, ResearchSource, VerifiedClaim
from tests.creative_helpers import build_video, make_image


def _lesson(hook: str = "Why does your brain sabotage your best plans?", closing: str = "So start with two minutes, not two hours.") -> LessonPackage:
    return LessonPackage(
        topic="Procrastination",
        title="Why You Procrastinate",
        concept="Procrastination",
        beats=[
            LessonBeat(beat_type=LessonBeatType.HOOK, narration=hook, caption="Your brain is avoiding discomfort", visual_prompt="Cinematic anime mentor holding a cracked hourglass in a dark dojo, no text, no watermark", duration_seconds=3.0),
            LessonBeat(beat_type=LessonBeatType.EXPLANATION, narration="Your brain treats hard tasks like threats and reaches for easy distractions instead.", caption="Discomfort triggers avoidance", visual_prompt="Anime mentor pushing away a glowing red orb of dread, no text, no watermark", duration_seconds=5.0),
            LessonBeat(beat_type=LessonBeatType.EXAMPLE, narration="Opening a textbook feels heavy until you shrink the first step down to a single page.", caption="Shrink the first step", visual_prompt="Close-up of an anime hand opening a single glowing book page, no text, no watermark", duration_seconds=5.0),
            LessonBeat(beat_type=LessonBeatType.TAKEAWAY, narration=closing, caption="Two minutes is enough to begin", visual_prompt="Anime mentor stepping onto a sunlit path at dawn, no text, no watermark", duration_seconds=4.0),
        ],
        poster_hook="Why Your Brain Avoids Hard Work",
        poster_takeaway="Shrink the first step until it feels easy to start.",
        diagram_steps=["Notice discomfort", "Shrink the step", "Start for two minutes"],
        anime_background_prompt="Cinematic anime dojo at dusk with crimson lanterns and a glowing scroll, no text, no watermark",
        hashtags=["#Psychology", "#Focus", "#Learn"],
        target_duration_seconds=20,
    )


class CreativeCriticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(openai_api_key=None, output_dir=self.root / "out")
        self.policy = CreativePolicy(require_narration=True)
        self.critic = CreativeCritic(self.settings, self.policy)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rubric_covers_all_thirteen_dimensions(self) -> None:
        self.assertEqual(len(DIMENSION_WEIGHTS), 13)
        self.assertAlmostEqual(sum(DIMENSION_WEIGHTS.values()), 1.0, places=4)

    def test_weak_black_opening_and_generic_hook_detected(self) -> None:
        imgs = [make_image(self.root / f"w{i}.png", ((10, 20, 40), (210, 120, 40)), m) for i, m in enumerate(("circle", "bars", "triangle"))]
        scenes = [
            {"color": "black", "duration": 1.2, "scene_type": "hook", "narration": "Hey everyone, welcome back to the channel.", "caption": "Welcome"},
            {"image": imgs[1], "duration": 3.0, "scene_type": "lesson", "narration": "Today we are going to talk about habits.", "caption": "Habits"},
            {"image": imgs[2], "duration": 3.0, "scene_type": "cta", "narration": "Follow for more videos like this.", "caption": "Follow"},
        ]
        video = build_video(self.root / "weak", scenes, fade=True)
        ev = asyncio.run(self.critic.evaluate(video, require_narration=True))
        self.assertLess(ev.dimension_scores["hook_strength"], 5.0)
        self.assertLess(ev.dimension_scores["first_second_impact"], 3.0)
        self.assertLess(ev.dimension_scores["payoff"], 6.5)
        self.assertTrue(any(w.start_seconds is not None and w.start_seconds < 0.3 for w in ev.weaknesses))
        self.assertEqual(ev.policy_outcome, CreativeOutcome.NEEDS_REVISION)
        for w in ev.weaknesses:
            self.assertGreater(len(w.recommended_correction), 20)
            self.assertNotEqual(w.recommended_correction.lower().strip(), "make it more engaging")

    def test_static_repetitive_video_reports_timestamps_and_owners(self) -> None:
        img = make_image(self.root / "dup.png", ((12, 18, 30), (160, 40, 50)), "grid")
        scenes = [
            {"image": img, "duration": 3.0, "scene_type": "hook", "static": True},
            {"image": img, "duration": 4.0, "scene_type": "lesson", "static": True},
            {"image": img, "duration": 3.0, "scene_type": "cta", "static": True},
        ]
        video = build_video(self.root / "static_dup", scenes, audio_kind="ambient")
        ev = asyncio.run(self.critic.evaluate(video, lesson=_lesson(), require_narration=True))
        self.assertLess(ev.dimension_scores["visual_variation"], 5.0)
        self.assertLess(ev.dimension_scores["retention_structure"], 7.0)
        self.assertTrue(any(w.dimension == "visual_variation" and w.scene_index is not None for w in ev.weaknesses))
        self.assertTrue(any(w.dimension == "audio_quality" and w.severity == WeaknessSeverity.CRITICAL for w in ev.weaknesses))
        self.assertNotIn("speech_recognition_unverified", ev.capabilities_unavailable)
        self.assertIn("missing_narration", ev.critical_issues)
        self.assertTrue(any(r.timestamp >= 0.0 for r in ev.retention_risk_points))

    def test_clipped_audio_reported(self) -> None:
        img = make_image(self.root / "clip.png", ((10, 30, 60), (220, 160, 60)), "bars")
        video = build_video(self.root / "clip", [{"image": img, "duration": 3.5, "scene_type": "hook"}], audio_kind="clipped")
        ev = asyncio.run(self.critic.evaluate(video))
        self.assertLess(ev.dimension_scores["audio_quality"], 6.0)
        self.assertTrue(any("clipping" in w.description.lower() for w in ev.weaknesses))

    def test_unsupported_claim_blocks_approval_despite_good_visuals(self) -> None:
        palettes = [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240))]
        scenes = [
            {"image": make_image(self.root / f"g{i}.png", p, m), "duration": 3.0, "scene_type": t, "narration": n}
            for i, (p, m, t, n) in enumerate(zip(palettes, ("circle", "bars", "triangle"), ("hook", "lesson", "cta"), (
                "Why does your brain avoid hard tasks?",
                "Studies prove 97.3 percent of people fail because of willpower.",
                "So shrink the first step and start today.",
            )))
        ]
        video = build_video(self.root / "unsupported", scenes)
        quality = QualityReport(
            approved=False,
            fact_check_score=4.0,
            originality_score=9.5,
            script_score=8.5,
            claim_checks=[ClaimCheck(sentence="Studies prove 97.3 percent of people fail because of willpower.", supported=False, note="Numbers not in Evidence Graph")],
            issues=["Unsupported numeric claim"],
            evidence_metrics=EvidenceMetrics(statements_checked=3, supported_statements=2, unsupported_statements=1, unsupported_rate=0.3333),
        )
        ev = asyncio.run(self.critic.evaluate(video, lesson=_lesson(), quality=quality, require_narration=True))
        self.assertIn("unsupported_claim", ev.critical_issues)
        self.assertLessEqual(ev.overall_score, 4.5)
        self.assertEqual(ev.policy_outcome, CreativeOutcome.NEEDS_REVISION)
        self.assertTrue(any(w.severity == WeaknessSeverity.CRITICAL and "97.3" in w.description for w in ev.weaknesses))

    def test_good_varied_video_outscores_weak_video(self) -> None:
        palettes = [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240)), ((30, 20, 60), (200, 220, 120))]
        motifs = ("circle", "bars", "triangle", "grid")
        lesson = _lesson()
        scenes = [
            {"image": make_image(self.root / f"ok{i}.png", p, m), "duration": b.duration_seconds, "scene_type": b.beat_type.value, "narration": b.narration, "caption": b.caption}
            for i, (p, m, b) in enumerate(zip(palettes, motifs, lesson.beats))
        ]
        good_video = build_video(self.root / "good", scenes)
        brief = ResearchBrief(
            topic="Procrastination",
            title="Why You Procrastinate",
            summary="The brain avoids tasks that trigger discomfort and responds well to smaller first steps.",
            sources=[ResearchSource(url="https://example.org/a", title="Task avoidance", relevance=0.9)],
            verified_claims=[VerifiedClaim(claim="The brain avoids tasks that trigger discomfort", source_url="https://example.org/a", evidence="Discomfort triggers avoidance")],
            audience_relevance="Everyone delays hard tasks.",
            content_angles=["Shrink the first step"],
            suggested_hook="Why does your brain sabotage your best plans?",
            confidence=0.85,
        )
        graph = EvidenceGraph.from_research_brief(brief)
        for b in lesson.beats:
            for sent in b.narration.split(". "):
                if sent.strip():
                    graph.verify_statement(sent.strip(), beat_type=b.beat_type.value)
        metrics = graph.refresh_metrics()
        quality = QualityReport(
            approved=True,
            fact_check_score=9.0,
            originality_score=9.5,
            script_score=8.8,
            claim_checks=[ClaimCheck(sentence="ok", supported=True, note="ok")],
            evidence_metrics=metrics,
        )
        good = asyncio.run(self.critic.evaluate(good_video, lesson=lesson, quality=quality, brief=brief, require_narration=True))
        self.assertGreater(good.overall_score, 7.0)
        self.assertEqual(good.factual_integrity["unsupported_sentences"], [])
        self.assertGreater(good.evidence_confidence, 0.7)
        self.assertTrue(any("no_vlm_fallback" in good.evaluation_method for _ in [0]))


if __name__ == "__main__":
    unittest.main()
