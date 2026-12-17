import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from app.agent.creative import (
    EvaluationContextBuilder,
    EvaluationDecisionState,
    EvaluationEngine,
    EvaluationReport,
    FindingState,
    NullTranscriptionBackend,
    VideoAnalyzer,
    evaluate_gate,
)
from app.agent.creative.contracts import ObservationSource
from app.agent.creative.models import FrameInterpretation
from app.agent.creative.rubric import DEFAULT_RUBRIC
from app.config import Settings
from app.schemas import ResearchBrief, ResearchSource, VerifiedClaim
from tests.creative_helpers import build_video, make_image
from tests.test_creative_critic import _lesson
from tests.test_revision_controller import _brief

GOOD_NARRATION = (
    "Why does your brain sabotage your best plans? "
    "Your brain treats hard tasks like threats and reaches for easy distractions instead. "
    "Opening a textbook feels heavy until you shrink the first step down to a single page. "
    "Start with two minutes, not two hours."
)


class MockTranscriptionBackend:
    name = "mock-asr/1.0"

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.transcribe = AsyncMock(side_effect=self._transcribe)

    async def is_available(self) -> bool:
        return True

    async def _transcribe(self, audio_path: Path) -> dict:
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)
        return self.payload


class MockVisionBackend:
    name = "mock-vlm/1.0"

    def __init__(self, interpretations: list[FrameInterpretation]) -> None:
        self.interpretations = interpretations

    async def is_available(self) -> bool:
        return True

    async def describe_frames(self, frames, context):
        return self.interpretations


def _transcript_payload(text: str, duration: float = 12.0) -> dict:
    return {
        "text": text,
        "language": "en",
        "segments": [
            {"start": 0.0, "end": duration / 2, "text": " ".join(text.split()[: len(text.split()) // 2])},
            {"start": duration / 2, "end": duration, "text": " ".join(text.split()[len(text.split()) // 2 :])},
            {"start": 1.0, "end": duration + 5.0, "text": "hallucinated out of range segment"},
        ],
    }


class EvaluationEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(openai_api_key=None, elevenlabs_api_key=None, output_dir=self.root / "out")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _varied_scenes(self, prefix: str = "s", caption: str = "Shrink the first step") -> list[dict]:
        palettes = [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240))]
        motifs = ["circle", "bars", "triangle"]
        types = ["hook", "lesson", "cta"]
        narrations = [
            "Why does your brain sabotage your best plans?",
            "Your brain treats hard tasks like threats and reaches for easy distractions instead.",
            "Start with two minutes, not two hours.",
        ]
        return [
            {
                "image": make_image(self.root / f"{prefix}_{i}.png", p, m),
                "duration": 4.0,
                "scene_type": t,
                "narration": n,
                "caption": caption,
            }
            for i, (p, m, t, n) in enumerate(zip(palettes, motifs, types, narrations))
        ]

    def _engine(self, analyzer: VideoAnalyzer | None = None) -> EvaluationEngine:
        cb = EvaluationContextBuilder(self.settings, analyzer=analyzer)
        return EvaluationEngine(self.settings, context_builder=cb)

    def test_valid_mp4_produces_twelve_dimension_report(self) -> None:
        video = build_video(self.root / "valid", self._varied_scenes("v"), audio_kind="speech_like")
        (video.parent / "lesson.json").write_text(_lesson().model_dump_json(indent=2), encoding="utf-8")
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        self.assertEqual(len(report.findings), 12)
        self.assertEqual({f.dimension for f in report.findings}, set(DEFAULT_RUBRIC.profiles["psychology_discipline"].dimension_weights))
        self.assertGreater(len(report.observations), 5)
        self.assertEqual(decision.publish_status, "pending_human_approval")
        for obs in report.observations:
            self.assertGreaterEqual(obs.start_seconds, 0.0)
            self.assertLessEqual(obs.start_seconds, report.duration_seconds)
            if obs.end_seconds is not None:
                self.assertLessEqual(obs.end_seconds, report.duration_seconds)

    def test_missing_invalid_and_remote_media_rejected(self) -> None:
        builder = EvaluationContextBuilder(self.settings)
        with self.assertRaises(FileNotFoundError):
            asyncio.run(builder.build(self.root / "missing.mp4"))
        with self.assertRaises(ValueError):
            asyncio.run(builder.build("https://example.com/video.mp4"))
        txt = self.root / "notes.txt"
        txt.write_text("not a video", encoding="utf-8")
        with self.assertRaises(ValueError):
            asyncio.run(builder.build(txt))
        bad_mp4 = self.root / "corrupt.mp4"
        bad_mp4.write_bytes(b"\x00\x01\x02not really an mp4")
        with self.assertRaises(ValueError):
            asyncio.run(builder.build(bad_mp4))

    def test_missing_transcription_backend_abstains_narration(self) -> None:
        video = build_video(self.root / "no_asr", self._varied_scenes("na"), audio_kind="speech_like")
        analyzer = VideoAnalyzer(self.settings, transcription_backend=NullTranscriptionBackend())
        report, decision = asyncio.run(self._engine(analyzer).evaluate_video(video))
        narr = next(f for f in report.findings if f.dimension.value == "narration_quality")
        self.assertEqual(narr.state, FindingState.INSUFFICIENT_EVIDENCE)
        self.assertIsNone(narr.score)
        self.assertIn("asr_transcription_unavailable", report.capabilities_unavailable)
        self.assertNotEqual(decision.decision_state, EvaluationDecisionState.EVALUATION_PASSED)

    def test_successful_asr_invocation_and_invalid_timestamp_filtering(self) -> None:
        video = build_video(self.root / "asr", self._varied_scenes("asr"), audio_kind="speech_like")
        (video.parent / "lesson.json").write_text(_lesson().model_dump_json(indent=2), encoding="utf-8")
        payload = _transcript_payload(GOOD_NARRATION, duration=12.0)
        payload["segments"].append({"start": -2.0, "end": 1.0, "text": "negative start"})
        payload["segments"].append({"start": 5.0, "end": 2.0, "text": "inverted"})
        backend = MockTranscriptionBackend(payload)
        analyzer = VideoAnalyzer(self.settings, transcription_backend=backend)
        report, _ = asyncio.run(self._engine(analyzer).evaluate_video(video))
        backend.transcribe.assert_awaited_once()
        asr_obs = [o for o in report.observations if o.kind.value == "speech_transcript"]
        self.assertGreaterEqual(len(asr_obs), 3)
        self.assertTrue(all(o.source == ObservationSource.MODEL for o in asr_obs))
        seg_obs = [o for o in asr_obs if o.metric == "transcript_segment"]
        self.assertEqual(len(seg_obs), 2, "Out-of-range, negative, and inverted ASR segments must be dropped")
        dropped = next(o for o in asr_obs if o.metric == "dropped_invalid_segments")
        self.assertEqual(dropped.value, 3)
        narr = next(f for f in report.findings if f.dimension.value == "narration_quality")
        self.assertEqual(narr.state, FindingState.EVALUATED)
        self.assertIsNotNone(narr.score)

    def test_external_video_without_captions_or_script_marks_missing_explicitly(self) -> None:
        video = build_video(self.root / "external", self._varied_scenes("ext"), write_storyboard=False)
        bundle = asyncio.run(EvaluationContextBuilder(self.settings).build(video))
        self.assertEqual(bundle.context.script_text, "")
        self.assertIn("script_unavailable", bundle.context.missing_information)
        self.assertIn("caption_metadata_unavailable", bundle.context.missing_information)
        self.assertIn("research_evidence_unavailable", bundle.context.missing_information)
        report, _ = asyncio.run(self._engine().evaluate_video(video))
        cap = next(f for f in report.findings if f.dimension.value == "caption_quality")
        fact = next(f for f in report.findings if f.dimension.value == "factual_reliability")
        self.assertEqual(cap.state, FindingState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(fact.state, FindingState.INSUFFICIENT_EVIDENCE)

    def test_caption_reading_speed_violation_detected(self) -> None:
        long_cap = "This is an extremely long on-screen caption that no mobile viewer can possibly finish reading"
        video = build_video(self.root / "fast_cap", self._varied_scenes("fc", caption=long_cap))
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        cap_f = next(f for f in report.findings if f.dimension.value == "caption_quality")
        self.assertLess(cap_f.score, 7.0)
        self.assertTrue(any("reading speed" in w.description for w in cap_f.weaknesses))
        self.assertEqual(decision.decision_state, EvaluationDecisionState.IMPROVEMENT_REQUIRED)

    def test_frozen_and_repeated_scenes_cited_in_report(self) -> None:
        img = make_image(self.root / "dup.png", ((12, 18, 30), (160, 40, 50)), "grid")
        scenes = [
            {"image": img, "duration": 4.0, "scene_type": "hook", "static": True, "narration": "Why does your brain avoid hard tasks?"},
            {"image": img, "duration": 4.0, "scene_type": "lesson", "static": True, "narration": "Your brain treats hard tasks like threats."},
            {"image": img, "duration": 4.0, "scene_type": "cta", "static": True, "narration": "Start with two minutes today."},
        ]
        video = build_video(self.root / "frozen_dup", scenes)
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        vv = next(f for f in report.findings if f.dimension.value == "visual_variety")
        self.assertLess(vv.score, 5.0)
        cited_kinds = {o.kind.value for o in report.observations if o.observation_id in vv.observation_ids}
        self.assertTrue({"motion", "visual_repetition"} & cited_kinds)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.IMPROVEMENT_REQUIRED)

    def test_clean_offline_video_without_semantic_models_needs_more_evidence(self) -> None:
        video = build_video(self.root / "clean_offline", self._varied_scenes("co"))
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        er = next(f for f in report.findings if f.dimension.value == "emotional_engagement")
        vr = next(f for f in report.findings if f.dimension.value == "visual_relevance")
        self.assertEqual(er.state, FindingState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(vr.state, FindingState.INSUFFICIENT_EVIDENCE)
        self.assertIn("visual_semantics", [k.value for k in report.missing_evidence])
        self.assertEqual(decision.decision_state, EvaluationDecisionState.NEEDS_MORE_EVIDENCE)

    def test_black_opening_blocks_quality_gate(self) -> None:
        scenes = [{"color": "black", "duration": 1.5, "scene_type": "hook", "narration": "Why wait?"}] + self._varied_scenes("bo")[1:]
        video = build_video(self.root / "black_open", scenes)
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        self.assertIn("black_opening", [c.code for c in report.critical_failures])
        self.assertEqual(decision.decision_state, EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE)
        self.assertEqual(report.publish_status, "blocked_by_quality_gate")

    def test_evidence_graph_unsupported_claim_blocks_despite_strong_visuals(self) -> None:
        scenes = self._varied_scenes("fact")
        scenes[1]["narration"] = "Studies prove 97.3 percent of people fail because of willpower."
        video = build_video(self.root / "bad_fact", scenes)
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
        (video.parent / "research_brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (video.parent / "script.json").write_text(_lesson().model_dump_json(indent=2), encoding="utf-8")
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        self.assertIn("unsupported_claim", [c.code for c in report.critical_failures])
        self.assertEqual(decision.decision_state, EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE)

    def test_narration_script_mismatch_detected_with_asr(self) -> None:
        video = build_video(self.root / "mismatch", self._varied_scenes("mm"), audio_kind="speech_like")
        (video.parent / "lesson.json").write_text(_lesson().model_dump_json(indent=2), encoding="utf-8")
        wrong_speech = "Quantum bananas dance on the purple satellite while volcanoes sing opera loudly tonight."
        backend = MockTranscriptionBackend(_transcript_payload(wrong_speech, duration=12.0))
        report, decision = asyncio.run(self._engine(VideoAnalyzer(self.settings, transcription_backend=backend)).evaluate_video(video))
        narr = next(f for f in report.findings if f.dimension.value == "narration_quality")
        self.assertTrue(any("diverges substantially" in w.description for w in narr.weaknesses))
        self.assertEqual(decision.decision_state, EvaluationDecisionState.IMPROVEMENT_REQUIRED)

    def test_caption_timing_drift_detected_with_verbatim_asr(self) -> None:
        scenes = self._varied_scenes("drift")
        scenes[0]["caption"] = "Start with two minutes"
        scenes[2]["caption"] = "Why does your brain sabotage"
        video = build_video(self.root / "drift", scenes, audio_kind="speech_like")
        spoken = (
            "Why does your brain sabotage your best plans? "
            "Your brain treats hard tasks like threats and reaches for easy distractions instead. "
            "Start with two minutes, not two hours."
        )
        payload = {
            "text": spoken,
            "segments": [
                {"start": 0.0, "end": 4.0, "text": "Why does your brain sabotage your best plans?"},
                {"start": 4.0, "end": 8.0, "text": "Your brain treats hard tasks like threats and reaches for easy distractions instead."},
                {"start": 8.0, "end": 12.0, "text": "Start with two minutes, not two hours."},
            ],
        }
        backend = MockTranscriptionBackend(payload)
        report, _ = asyncio.run(self._engine(VideoAnalyzer(self.settings, transcription_backend=backend)).evaluate_video(video))
        cap = next(f for f in report.findings if f.dimension.value == "caption_quality")
        drift_ws = [w for w in cap.weaknesses if "different scene's time window" in w.description]
        self.assertEqual(len(drift_ws), 2)
        self.assertEqual({w.scene_index for w in drift_ws}, {0, 2})

    def test_paraphrased_editorial_captions_not_penalized_as_mismatch(self) -> None:
        video = build_video(self.root / "paraphrase", self._varied_scenes("para", caption="Discomfort triggers avoidance"), audio_kind="speech_like")
        (video.parent / "lesson.json").write_text(_lesson().model_dump_json(indent=2), encoding="utf-8")
        backend = MockTranscriptionBackend(_transcript_payload(GOOD_NARRATION, duration=12.0))
        report, _ = asyncio.run(self._engine(VideoAnalyzer(self.settings, transcription_backend=backend)).evaluate_video(video))
        cap = next(f for f in report.findings if f.dimension.value == "caption_quality")
        self.assertGreaterEqual(cap.score, 8.5)
        self.assertFalse(any("mismatch" in w.description for w in cap.weaknesses))
        self.assertTrue(any("paraphrase" in lim for lim in cap.limitations))

    def test_semantic_visual_mismatch_abstains_offline_and_scores_with_vlm(self) -> None:
        video = build_video(self.root / "vis_mismatch", self._varied_scenes("vm"))
        (video.parent / "research_brief.json").write_text(_brief().model_dump_json(indent=2), encoding="utf-8")
        offline_report, _ = asyncio.run(self._engine().evaluate_video(video))
        vr_off = next(f for f in offline_report.findings if f.dimension.value == "visual_relevance")
        self.assertEqual(vr_off.state, FindingState.INSUFFICIENT_EVIDENCE)

        vlm = MockVisionBackend([
            FrameInterpretation(timestamp=2.0, scene_index=0, description="Unrelated abstract pattern", scene_relevance_score=1.5, emotional_tone="neutral", model_name="mock-vlm/1.0"),
            FrameInterpretation(timestamp=6.0, scene_index=1, description="Unrelated geometric bars", scene_relevance_score=2.0, emotional_tone="neutral", model_name="mock-vlm/1.0"),
            FrameInterpretation(timestamp=10.0, scene_index=2, description="Unrelated triangle", scene_relevance_score=1.0, emotional_tone="flat", model_name="mock-vlm/1.0"),
        ])
        vlm_report, _ = asyncio.run(self._engine(VideoAnalyzer(self.settings, vision_backend=vlm)).evaluate_video(video))
        vr_vlm = next(f for f in vlm_report.findings if f.dimension.value == "visual_relevance")
        self.assertEqual(vr_vlm.state, FindingState.EVALUATED)
        self.assertLess(vr_vlm.score, 3.0)
        self.assertEqual(vr_vlm.source, ObservationSource.MODEL)

    def test_report_serialization_round_trip_reproduces_gate(self) -> None:
        video = build_video(self.root / "roundtrip", self._varied_scenes("rt"))
        report, decision = asyncio.run(self._engine().evaluate_video(video))
        restored = EvaluationReport.model_validate_json(report.model_dump_json(indent=2))
        self.assertEqual(restored, report)
        self.assertEqual(evaluate_gate(restored), decision)


class EvaluationCliTests(unittest.TestCase):
    def test_cli_exit_codes_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(openai_api_key=None, output_dir=root / "out")
            palettes = [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240))]
            scenes = [
                {"image": make_image(root / f"c_{i}.png", p, m), "duration": 3.5, "scene_type": t, "narration": n, "caption": "Start small"}
                for i, (p, m, t, n) in enumerate(zip(palettes, ["circle", "bars", "triangle"], ["hook", "lesson", "cta"], [
                    "Why does your brain avoid hard tasks?", "Your brain treats hard tasks like threats.", "Start with two minutes."
                ]))
            ]
            clean = build_video(root / "clean", scenes)
            blocked = build_video(root / "blocked", [{"color": "black", "duration": 1.5, "scene_type": "hook"}] + scenes[1:])
            corrupt = root / "corrupt.mp4"
            corrupt.write_bytes(b"not a video")
            env = {**os.environ, "OUTPUT_DIR": str(root / "out")}

            def run_cli(*cli_args: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [sys.executable, "-m", "app.cli", *cli_args],
                    capture_output=True, text=True, env=env, timeout=90,
                )

            r_clean = run_cli("--evaluate-video", str(clean), "--report-out", str(root / "clean.json"))
            self.assertEqual(r_clean.returncode, 2, r_clean.stdout + r_clean.stderr)
            saved = EvaluationReport.model_validate_json((root / "clean.json").read_text(encoding="utf-8"))
            self.assertEqual(saved.decision_state, EvaluationDecisionState.NEEDS_MORE_EVIDENCE)

            r_block = run_cli("--evaluate-video", str(blocked), "--report-out", str(root / "blocked.json"))
            self.assertEqual(r_block.returncode, 3, r_block.stdout + r_block.stderr)
            self.assertIn("blocked_by_quality_gate", r_block.stdout)

            r_missing = run_cli("--evaluate-video", str(root / "nope.mp4"))
            self.assertEqual(r_missing.returncode, 4)
            r_corrupt = run_cli("--evaluate-video", str(corrupt))
            self.assertEqual(r_corrupt.returncode, 4)


if __name__ == "__main__":
    unittest.main()
