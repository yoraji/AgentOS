import asyncio
import tempfile
import unittest
from pathlib import Path

from app.agent.creative import NullVisionBackend, VideoAnalyzer
from app.config import Settings
from tests.creative_helpers import build_video, make_image


class FailingVisionBackend(NullVisionBackend):
    name = "failing-vision"

    async def is_available(self) -> bool:
        return True

    async def describe_frames(self, frames, context):
        raise RuntimeError("vision endpoint exploded")


class VideoAnalyzerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(openai_api_key=None, output_dir=self.root / "out")
        self.analyzer = VideoAnalyzer(self.settings)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_static_video_detects_frozen_and_ambient_pad(self) -> None:
        img = make_image(self.root / "static.png", ((10, 14, 24), (90, 20, 30)), "circle")
        video = build_video(
            self.root / "static",
            [{"image": img, "duration": 8.0, "scene_type": "hook", "static": True}],
            audio_kind="ambient",
        )
        report = asyncio.run(self.analyzer.analyze(video))
        self.assertEqual(report.width, 360)
        self.assertEqual(report.height, 640)
        self.assertGreaterEqual(report.duration_seconds, 7.5)
        self.assertEqual(len(report.scenes), 1)
        self.assertTrue(any(f.duration_seconds >= 3.0 for f in report.frozen_intervals))
        self.assertEqual(report.audio.narration_status, "ambient_pad_only")
        self.assertFalse(report.audio.speech_detected)
        self.assertIn("vlm_scene_relevance_unavailable", report.capabilities_unavailable)

    def test_black_opening_detected(self) -> None:
        img = make_image(self.root / "after.png", ((10, 20, 40), (200, 120, 40)), "bars")
        video = build_video(
            self.root / "black_open",
            [
                {"color": "black", "duration": 1.5, "scene_type": "hook"},
                {"image": img, "duration": 3.0, "scene_type": "lesson"},
            ],
        )
        report = asyncio.run(self.analyzer.analyze(video))
        self.assertTrue(any(b.kind == "black" and b.start_seconds < 0.2 and b.duration_seconds >= 1.0 for b in report.blank_intervals))
        self.assertLess(report.opening_luma, 12.0)

    def test_silent_audio_detected(self) -> None:
        img = make_image(self.root / "silent.png", ((20, 40, 80), (220, 160, 60)), "triangle")
        video = build_video(self.root / "silent", [{"image": img, "duration": 4.0}], audio_kind="silence")
        report = asyncio.run(self.analyzer.analyze(video))
        self.assertEqual(report.audio.narration_status, "silent")
        self.assertFalse(report.audio.speech_detected)

    def test_clipped_audio_detected(self) -> None:
        img = make_image(self.root / "clip.png", ((20, 40, 80), (220, 160, 60)), "triangle")
        video = build_video(self.root / "clip", [{"image": img, "duration": 3.0}], audio_kind="clipped")
        report = asyncio.run(self.analyzer.analyze(video))
        self.assertGreater(report.audio.clipping_ratio, 0.05)

    def test_repeated_scenes_detected(self) -> None:
        img = make_image(self.root / "dup.png", ((12, 18, 30), (160, 40, 50)), "grid")
        video = build_video(
            self.root / "repeated",
            [
                {"image": img, "duration": 2.5, "scene_type": "hook"},
                {"image": img, "duration": 2.5, "scene_type": "lesson"},
                {"image": img, "duration": 2.5, "scene_type": "cta"},
            ],
        )
        report = asyncio.run(self.analyzer.analyze(video))
        self.assertEqual(len(report.scenes), 3)
        self.assertGreaterEqual(len(report.repeated_scenes), 2)
        self.assertTrue(any(p.scene_a == 0 and p.scene_b == 1 for p in report.repeated_scenes))

    def test_varied_moving_video_has_no_false_positives(self) -> None:
        palettes = [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240))]
        motifs = ["circle", "bars", "triangle"]
        scenes = [
            {"image": make_image(self.root / f"v{i}.png", p, m), "duration": 3.0, "scene_type": t}
            for i, (p, m, t) in enumerate(zip(palettes, motifs, ("hook", "lesson", "cta")))
        ]
        video = build_video(self.root / "varied", scenes)
        report = asyncio.run(self.analyzer.analyze(video))
        self.assertEqual(len(report.scenes), 3)
        self.assertEqual(report.repeated_scenes, [])
        self.assertEqual(report.frozen_intervals, [])
        self.assertTrue(report.audio.speech_detected)
        self.assertEqual(report.blank_intervals, [])

    def test_vision_backend_failure_degrades_gracefully(self) -> None:
        img = make_image(self.root / "fail.png", ((10, 20, 50), (220, 60, 40)), "circle")
        video = build_video(self.root / "fail", [{"image": img, "duration": 2.5}])
        analyzer = VideoAnalyzer(self.settings, vision_backend=FailingVisionBackend())
        report = asyncio.run(analyzer.analyze(video))
        self.assertTrue(any(c.startswith("vlm_error:") for c in report.capabilities_unavailable))
        self.assertEqual(report.frame_interpretations, [])

    def test_real_final_mp4_if_available(self) -> None:
        real = Path("output/20261212-234921-pipeline-how-long-does-it-really-take-to-bu/final.mp4")
        if not real.exists():
            self.skipTest("Real pipeline output not present")
        report = asyncio.run(self.analyzer.analyze(real, work_dir=self.root / "real"))
        self.assertEqual((report.width, report.height), (1080, 1920))
        self.assertEqual(len(report.scenes), 4)
        self.assertGreater(sum(f.duration_seconds for f in report.frozen_intervals), 5.0)
        self.assertEqual(report.audio.narration_status, "ambient_pad_only")


if __name__ == "__main__":
    unittest.main()
