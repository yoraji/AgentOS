import asyncio
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from app.agent.creative import CreativePolicy
from app.agent.creative.asset_graph import AssetGraph
from app.agent.creative.revision_controller import RevisionController
from app.agent.production_agent import ProductionAgent
from app.agent.react.executor import ToolExecutor
from app.agent.react.registry import ToolRegistry
from app.agent.react.state import ReActState
from app.config import Settings
from app.schemas import ResearchBrief, ResearchSource, VerifiedClaim
from tests.creative_helpers import build_video, make_image
from tests.test_creative_critic import _lesson


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _brief() -> ResearchBrief:
    return ResearchBrief(
        topic="Procrastination",
        title="Why You Procrastinate",
        summary="Your brain treats hard tasks like threats and reaches for easy distractions. Shrinking the first step lowers resistance.",
        sources=[ResearchSource(url="https://example.org/procrastination", title="Task avoidance research", relevance=0.9)],
        verified_claims=[
            VerifiedClaim(claim="Your brain treats hard tasks like threats and reaches for easy distractions", source_url="https://example.org/procrastination", evidence="Your brain treats hard tasks like threats and reaches for easy distractions instead."),
            VerifiedClaim(claim="Shrinking the first step lowers resistance", source_url="https://example.org/procrastination", evidence="Opening a textbook feels heavy until you shrink the first step down to a single page."),
        ],
        audience_relevance="Everyone delays hard tasks.",
        content_angles=["Shrink the first step"],
        suggested_hook="Why does your brain sabotage your best plans?",
        confidence=0.85,
    )


class AssetGraphTests(unittest.TestCase):
    def test_transitive_invalidation_prevents_stale_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lesson = _lesson()
            (root / "lesson.json").write_text(lesson.model_dump_json(), encoding="utf-8")
            (root / "storyboard.json").write_text(lesson.to_storyboard().model_dump_json(), encoding="utf-8")
            graph = AssetGraph.from_lesson("vid", lesson, root)
            graph.invalidate(["script:beat_02"])
            for stale in ("script:beat_02", "visual_prompt:beat_02", "image:scene_02", "overlay:scene_02", "audio:scene_02", "segment:scene_02", "audio:voiceover", "video:final"):
                self.assertFalse(graph.is_reusable(stale), stale)
            for kept in ("script:beat_00", "image:scene_00", "audio:scene_01", "segment:scene_03"):
                self.assertTrue(graph.is_reusable(kept), kept)


class RevisionControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(
            openai_api_key=None,
            elevenlabs_api_key=None,
            output_dir=self.root / "out",
            image_provider="procedural",
            video_width=1080,
            video_height=1920,
            video_fps=12,
        )
        self.policy = CreativePolicy(require_narration=False, max_revision_attempts=1)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_pipeline_run(self, name: str, hook: str) -> Path:
        run_dir = self.root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        lesson = _lesson(hook=hook, closing="Start with two minutes, not two hours.")
        (run_dir / "lesson.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "research_brief.json").write_text(_brief().model_dump_json(indent=2), encoding="utf-8")
        palettes = [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240)), ((30, 20, 60), (200, 220, 120))]
        motifs = ["circle", "bars", "triangle", "grid"]
        distinct_images = {
            i: make_image(run_dir / f"source_{i}.png", p, m)
            for i, (p, m) in enumerate(zip(palettes, motifs))
        }
        prod = asyncio.run(ProductionAgent(self.settings).produce(lesson, run_dir, seed=7, reuse_scene_images=distinct_images))
        self.assertTrue(Path(prod.video_path).exists())
        return run_dir

    def test_weak_hook_revision_regenerates_only_hook_scene(self) -> None:
        run_dir = self._make_pipeline_run("weak_hook", "Hey everyone, welcome back to the channel. Today we are going to talk about why you procrastinate on hard tasks.")
        v1_sha = _sha(run_dir / "final.mp4")
        v1_score_before = asyncio.run(RevisionController(self.settings, self.policy).evaluate_existing(run_dir / "final.mp4"))[1].overall_score

        controller = RevisionController(self.settings, self.policy)
        result = asyncio.run(controller.improve(run_dir, max_attempts=1))

        self.assertEqual(_sha(run_dir / "final.mp4"), v1_sha, "v1 final.mp4 must remain immutable")
        self.assertEqual(result["best_version"], 2, result)
        manifest = json.loads((run_dir / "versions" / "v2" / "assets_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["generated_scene_images"], [0])
        self.assertEqual(manifest["reused_scene_images"], [1, 2, 3])
        self.assertEqual(result["publish_status"], "pending_human_approval")
        v2_score = result["best_evaluation"]["overall_score"]
        self.assertGreater(v2_score, v1_score_before)

    def test_motion_only_revision_reuses_every_image_and_audio(self) -> None:
        run_dir = self.root / "motion_only"
        (run_dir / "frames").mkdir(parents=True, exist_ok=True)
        imgs = [
            make_image(run_dir / "frames" / f"scene_{i}.png", p, m)
            for i, (p, m) in enumerate(zip(
                [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240)), ((30, 20, 60), (200, 220, 120))],
                ["circle", "bars", "triangle", "grid"],
            ))
        ]
        lesson = _lesson()
        (run_dir / "lesson.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")
        asyncio.run(
            ProductionAgent(self.settings).produce(
                lesson,
                run_dir,
                seed=7,
                reuse_scene_images={i: p for i, p in enumerate(imgs)},
                motion_profile="static",
                transition="fade",
            )
        )

        controller = RevisionController(self.settings, self.policy)
        v1_ev = asyncio.run(controller.evaluate_existing(run_dir / "final.mp4"))[1]
        self.assertTrue(any(w.owner_component.value == "renderer" for w in v1_ev.weaknesses))

        result = asyncio.run(controller.improve(run_dir, max_attempts=1))
        manifest = json.loads((run_dir / "versions" / "v2" / "assets_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["generated_scene_images"], [])
        self.assertEqual(manifest["reused_scene_images"], [0, 1, 2, 3])
        self.assertEqual(manifest["generated_audio_scenes"], [])
        self.assertEqual(manifest["reused_segments"], [])
        v2_report = asyncio.run(controller.analyzer.analyze(Path(result["best_video_path"])))
        self.assertEqual(sum(f.duration_seconds for f in v2_report.frozen_intervals), 0.0)
        self.assertEqual(v2_report.blank_intervals, [])

    def test_react_tools_enforce_pydantic_and_registry(self) -> None:
        registry = ToolRegistry()
        registry.register("demo", "demo", __import__("app.agent.creative.revision_controller", fromlist=["RegenerateSceneArgs"]).RegenerateSceneArgs, lambda a, s: asyncio.sleep(0, result=a))
        executor = ToolExecutor(registry)
        state = ReActState(task="t", agent_name="test")
        bad_args = asyncio.run(executor.execute("demo", {"beat_indices": "all"}, state))
        self.assertFalse(bad_args.ok)
        unknown = asyncio.run(executor.execute("shell_exec", {"cmd": "ls"}, state))
        self.assertFalse(unknown.ok)


if __name__ == "__main__":
    unittest.main()
