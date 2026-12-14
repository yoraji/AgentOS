import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.agent.educator_agent import EducatorAgent
from app.agent.educator_persona import AI_CURRICULUM, ANIME_FILM_STYLE, BEAT_VISUALS, SENSEI_CHARACTER_ANCHOR
from app.agent.prompt_utils import MAX_VISUAL_PROMPT_LENGTH, normalize_visual_prompt
from app.agent.script_agent import ScriptAgent
from app.config import Settings
from app.schemas import LessonBeat, LessonBeatType, ResearchBrief, ResearchSource, VerifiedClaim
from app.services.lesson_pipeline import LessonPipeline


def _make_beat(prompt: str) -> LessonBeat:
    return LessonBeat(
        beat_type=LessonBeatType.EXPLANATION,
        narration="A context window is the limited amount of text an AI model can see.",
        caption="Context window in plain English",
        visual_prompt=prompt,
        diagram_label="CONTEXT WINDOW",
        duration_seconds=8.0,
    )


class VisualPromptNormalizationTests(unittest.TestCase):
    def test_1_normal_visual_prompt_accepted(self) -> None:
        prompt = (
            "wide cinematic shot of an anime mentor unrolling a glowing scroll in a dark stone dojo, "
            "cel-shaded, crimson rim light, 9:16, no text, no watermark"
        )
        self.assertLessEqual(len(prompt), MAX_VISUAL_PROMPT_LENGTH)
        self.assertEqual(normalize_visual_prompt(prompt), prompt)
        beat = _make_beat(prompt)
        self.assertEqual(beat.visual_prompt, prompt)

    def test_2_oversized_generated_prompt_handled(self) -> None:
        oversized = (
            "wide cinematic shot of the top edge of a glowing scroll dissolving into crimson embers, "
            f"{SENSEI_CHARACTER_ANCHOR}, {ANIME_FILM_STYLE}, "
            "main action centered in the middle band of the frame, "
            "darker atmospheric negative space in the upper third and lower third for clean typography, "
            "extra fine fabric detail, cinematic depth of field, floating dust particles, volumetric haze"
        )
        self.assertGreater(len(oversized), MAX_VISUAL_PROMPT_LENGTH)
        normalized = normalize_visual_prompt(oversized)
        self.assertLessEqual(len(normalized), MAX_VISUAL_PROMPT_LENGTH)
        beat = _make_beat(normalized)
        self.assertEqual(beat.visual_prompt, normalized)

    def test_3_important_visual_instructions_preserved(self) -> None:
        oversized = (
            "close-up of the top edge of a glowing scroll dissolving into crimson embers and ash "
            "while fresh golden text pushes upward from below, "
            f"{SENSEI_CHARACTER_ANCHOR}, {ANIME_FILM_STYLE}, "
            "main action centered in the middle band of the frame"
        )
        normalized = normalize_visual_prompt(oversized)
        self.assertIn("glowing scroll dissolving into crimson embers", normalized)
        self.assertIn("short black hair", normalized)
        self.assertIn("crimson inner lining", normalized)
        self.assertIn("anime film still", normalized)
        self.assertIn("cel-shading", normalized)
        self.assertIn("9:16", normalized)
        self.assertIn("no text", normalized)
        self.assertIn("no watermark", normalized)
        self.assertFalse(normalized.endswith((",", ";", ":", "and", "the", "of")))
        self.assertEqual(normalize_visual_prompt(normalized), normalized)

    def test_4_offline_generation_produces_valid_beats(self) -> None:
        async def run_all() -> None:
            settings = Settings(openai_api_key=None)
            agent = EducatorAgent(settings)
            topics = [entry["hook_question"] for entry in AI_CURRICULUM] + ["What is an AI context window?", "Explain quantum computing"]
            for topic in topics:
                for duration in (20, 30, 45, 60, 75):
                    result = await agent.generate_lesson(str(topic), target_duration_seconds=duration, seed=7)
                    for beat in result.lesson.beats:
                        self.assertGreaterEqual(len(beat.visual_prompt), 10)
                        self.assertLessEqual(len(beat.visual_prompt), MAX_VISUAL_PROMPT_LENGTH)
                    self.assertLessEqual(len(result.lesson.anime_background_prompt), 900)

        asyncio.run(run_all())

    def test_5_online_generation_enforces_same_constraints(self) -> None:
        oversized = (
            "anime mentor examining a glowing context scroll in a dark dojo, "
            f"{SENSEI_CHARACTER_ANCHOR}, {ANIME_FILM_STYLE}, "
            "main action centered in the middle band of the frame, "
            "darker atmospheric negative space in the upper third and lower third for clean typography"
        )
        self.assertGreater(len(oversized), MAX_VISUAL_PROMPT_LENGTH)

        llm_payload = {
            "topic": "What is an AI context window?",
            "title": "Context Window Explained",
            "concept": "Context Window",
            "lesson_number": 1,
            "beats": [
                {
                    "beat_type": "hook",
                    "narration": "Why does AI forget your earlier instructions?",
                    "caption": "Why AI forgets instructions",
                    "visual_prompt": oversized,
                    "diagram_label": "AI EXPLAINED",
                    "duration_seconds": 4.0,
                },
                {
                    "beat_type": "explanation",
                    "narration": "A context window is the limited text an AI can see at once, like a scroll.",
                    "caption": "Limited memory scroll",
                    "visual_prompt": oversized,
                    "diagram_label": "CONTEXT WINDOW",
                    "duration_seconds": 8.0,
                },
                {
                    "beat_type": "example",
                    "narration": "In a long chat, your first instructions get pushed off the scroll.",
                    "caption": "Long chats push old rules out",
                    "visual_prompt": oversized,
                    "diagram_label": "REAL EXAMPLE",
                    "duration_seconds": 8.0,
                },
                {
                    "beat_type": "takeaway",
                    "narration": "Summarize long chats and repeat key rules at the end.",
                    "caption": "Summarize long chats often",
                    "visual_prompt": oversized,
                    "diagram_label": "KEY TAKEAWAY",
                    "duration_seconds": 6.0,
                },
            ],
            "poster_hook": "Why does AI forget your earlier instructions?",
            "poster_takeaway": "Repeat key instructions at the end of long chats.",
            "diagram_steps": ["NEW TEXT", "SCROLL FULL", "OLDEST FADES"],
            "anime_background_prompt": "cinematic anime dojo with a glowing scroll, no text, no watermark",
            "hashtags": ["#LearnAI", "#AI", "#TechTok"],
            "is_aigc": True,
        }

        plan_payload = {
            "concept": "Context Window",
            "common_misconception": "AI remembers every message forever.",
            "plain_definition": "The limited text an AI model can see at one time.",
            "sensei_metaphor": "a scroll with limited space",
            "concrete_example": "Long chats push out early instructions.",
            "key_takeaway": "Summarize long chats often.",
            "diagram_steps": ["NEW TEXT", "SCROLL FULL", "OLDEST FADES"],
        }

        def make_response(payload: dict) -> AsyncMock:
            resp = AsyncMock()
            resp.raise_for_status = lambda: None
            resp.json = lambda: {"choices": [{"message": {"content": json.dumps(payload)}}]}
            return resp

        critic_payload = {
            "score": 9.0,
            "hook_strength": 9.0,
            "clarity_score": 9.0,
            "pacing_score": 9.0,
            "strengths": ["Clear question"],
            "issues": [],
            "revision_notes": [],
            "approved": True,
        }

        async def route_post(url, json=None, headers=None):
            system_msg = json["messages"][0]["content"]
            if "curriculum architect" in system_msg:
                return make_response(plan_payload)
            if "strict editor" in system_msg:
                return make_response(critic_payload)
            return make_response(llm_payload)

        async def run_online() -> None:
            settings = Settings(openai_api_key="test-key")
            agent = EducatorAgent(settings)
            post_mock = AsyncMock(side_effect=route_post)
            with patch("httpx.AsyncClient.post", new=post_mock):
                result = await agent.generate_lesson("What is an AI context window?", target_duration_seconds=30)
                self.assertGreaterEqual(post_mock.await_count, 2)
            for beat in result.lesson.beats:
                self.assertLessEqual(len(beat.visual_prompt), MAX_VISUAL_PROMPT_LENGTH)
                self.assertIn("glowing context scroll", beat.visual_prompt)

        asyncio.run(run_online())

    def test_6_production_pipeline_continues_after_normalization(self) -> None:
        async def run_pipeline() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                settings = Settings(
                    openai_api_key=None,
                    image_provider="procedural",
                    output_dir=Path(tmp),
                )
                pipeline = LessonPipeline(settings)
                response = await pipeline.generate("What is an AI context window?", target_duration_seconds=30, seed=7)
                image_path = Path(response.image_path)
                self.assertTrue(image_path.exists())
                self.assertEqual((response.width, response.height), (1080, 1920))
                self.assertTrue(all(check.passed for check in response.quality_checks))
                for beat in response.lesson.beats:
                    self.assertLessEqual(len(beat.visual_prompt), MAX_VISUAL_PROMPT_LENGTH)
                storyboard = response.lesson.to_storyboard()
                self.assertEqual(len(storyboard.scenes), len(response.lesson.beats))
                for scene in storyboard.scenes:
                    self.assertLessEqual(len(scene.visual_prompt), MAX_VISUAL_PROMPT_LENGTH)

        asyncio.run(run_pipeline())


if __name__ == "__main__":
    unittest.main()
