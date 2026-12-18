"""ALLOW_OFFLINE_FALLBACK=false: a missing provider or a failed Claude call stops the run, naming the agent."""

import asyncio
import unittest
import unittest.mock
from unittest.mock import AsyncMock, patch

from app.agent.art_director import LessonArtDirector
from app.agent.audience_intelligence import AudienceIntelligence
from app.agent.llm import LLMClient, LLMFailureError
from app.config import Settings


def _strict(**kwargs: object) -> Settings:
    return Settings(allow_offline_fallback=False, **kwargs)  # type: ignore[arg-type]


class MissingProviderTests(unittest.TestCase):
    def test_no_provider_raises_when_fallback_disabled(self) -> None:
        client = LLMClient(_strict(anthropic_api_key=None, openai_api_key=None))
        with self.assertRaises(LLMFailureError) as ctx:
            _ = client.available
        self.assertIn("ANTHROPIC_API_KEY", str(ctx.exception))

    def test_explicit_offline_raises_when_fallback_disabled(self) -> None:
        with self.assertRaises(LLMFailureError):
            _ = LLMClient(_strict(llm_provider="offline", anthropic_api_key="k")).available

    def test_no_provider_is_offline_when_fallback_allowed(self) -> None:
        client = LLMClient(Settings(allow_offline_fallback=True, anthropic_api_key=None, openai_api_key=None))
        self.assertFalse(client.available)

    def test_default_is_strict(self) -> None:
        self.assertFalse(Settings.model_fields["allow_offline_fallback"].default)


class FailedCallTests(unittest.TestCase):
    def test_offline_fallback_raises_with_agent_name(self) -> None:
        client = LLMClient(_strict(anthropic_api_key="k"))
        with self.assertRaises(LLMFailureError) as ctx:
            client.offline_fallback("Critic", TimeoutError("slow"))
        self.assertIn("Critic", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, TimeoutError)

    def test_audience_agent_propagates_claude_failure(self) -> None:
        agent = AudienceIntelligence(_strict(anthropic_api_key="k"))
        with patch.object(agent, "_assess_llm", new=AsyncMock(side_effect=RuntimeError("Claude down"))):
            with self.assertRaises(LLMFailureError) as ctx:
                asyncio.run(agent.assess("Why do we procrastinate?"))
        self.assertIn("AudienceIntelligence", str(ctx.exception))

    def test_art_director_propagates_claude_failure(self) -> None:
        director = LessonArtDirector(_strict(anthropic_api_key="k"))
        lesson = unittest.mock.MagicMock(anime_background_prompt="a dojo at night")
        with patch.object(director.llm, "complete_json", new=AsyncMock(side_effect=RuntimeError("Claude down"))):
            with self.assertRaises(LLMFailureError) as ctx:
                asyncio.run(director.direct(lesson))
        self.assertIn("ArtDirector", str(ctx.exception))

    def test_failure_falls_back_when_allowed(self) -> None:
        director = LessonArtDirector(Settings(allow_offline_fallback=True, anthropic_api_key="k"))
        lesson = unittest.mock.MagicMock(anime_background_prompt="a dojo at night")
        with patch.object(director.llm, "complete_json", new=AsyncMock(side_effect=RuntimeError("Claude down"))):
            brief = asyncio.run(director.direct(lesson))
        self.assertTrue(brief.prompt)


if __name__ == "__main__":
    unittest.main()
