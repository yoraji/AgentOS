import asyncio
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import BaseModel

from app.agent.llm import LLMClient, _extract_json_text
from app.config import Settings


class Out(BaseModel):
    title: str
    score: int


def _claude_response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=None,
    )


class ProviderResolutionTests(unittest.TestCase):
    def test_auto_prefers_claude_then_openai_then_offline(self) -> None:
        self.assertEqual(Settings(anthropic_api_key="a", openai_api_key="o").active_llm_provider, "anthropic")
        self.assertEqual(Settings(anthropic_api_key=None, openai_api_key="o").active_llm_provider, "openai")
        self.assertIsNone(Settings(anthropic_api_key=None, openai_api_key=None).active_llm_provider)

    def test_explicit_provider_overrides(self) -> None:
        s = Settings(llm_provider="openai", anthropic_api_key="a", openai_api_key="o")
        self.assertEqual(s.active_llm_provider, "openai")
        self.assertEqual(s.active_llm_model, s.openai_model)
        self.assertIsNone(Settings(llm_provider="offline", anthropic_api_key="a").active_llm_provider)
        self.assertEqual(Settings(llm_provider="anthropic", anthropic_api_key=None).active_llm_provider, "anthropic")

    def test_json_extraction_strips_fences_and_prose(self) -> None:
        self.assertEqual(_extract_json_text('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(_extract_json_text('Here you go: {"a": 1} done'), '{"a": 1}')


class ClaudeClientTests(unittest.TestCase):
    def _client(self) -> LLMClient:
        return LLMClient(Settings(anthropic_api_key="test-key", openai_api_key=None, anthropic_effort="low"))

    def test_claude_request_shape_and_validation(self) -> None:
        create = AsyncMock(return_value=_claude_response('{"title": "Hi", "score": 3}'))
        fake = SimpleNamespace(messages=SimpleNamespace(create=create))
        llm = self._client()
        with patch.object(LLMClient, "_anthropic_client", return_value=fake):
            out = asyncio.run(llm.complete_json(Out, "sys", "user", temperature=0.7, max_tokens=500))
        self.assertEqual(out, Out(title="Hi", score=3))
        kwargs = create.await_args.kwargs
        self.assertEqual(kwargs["model"], "claude-opus-5-5")
        self.assertNotIn("temperature", kwargs)  # sampling params are rejected by current Claude models
        self.assertEqual(kwargs["output_config"], {"effort": "low"})
        self.assertEqual(kwargs["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertGreaterEqual(kwargs["max_tokens"], 8000)

    def test_claude_repairs_invalid_json_once(self) -> None:
        create = AsyncMock(side_effect=[_claude_response('{"title": "Hi"}'), _claude_response('{"title": "Hi", "score": 1}')])
        fake = SimpleNamespace(messages=SimpleNamespace(create=create))
        with patch.object(LLMClient, "_anthropic_client", return_value=fake):
            out = asyncio.run(self._client().complete_json(Out, "sys", "user"))
        self.assertEqual(out.score, 1)
        self.assertEqual(create.await_count, 2)
        self.assertIn("failed schema validation", create.await_args.kwargs["messages"][0]["content"])

    def test_claude_refusal_raises(self) -> None:
        create = AsyncMock(return_value=_claude_response("", stop_reason="refusal"))
        fake = SimpleNamespace(messages=SimpleNamespace(create=create))
        with patch.object(LLMClient, "_anthropic_client", return_value=fake):
            with self.assertRaises(RuntimeError):
                asyncio.run(self._client().complete_json(Out, "sys", "user"))

    def test_offline_raises(self) -> None:
        llm = LLMClient(Settings(anthropic_api_key=None, openai_api_key=None))
        self.assertFalse(llm.available)
        with self.assertRaises(RuntimeError):
            asyncio.run(llm.complete_json(Out, "sys", "user"))


class ConcurrentTTSTests(unittest.TestCase):
    def test_remote_tts_runs_concurrently_and_preserves_order(self) -> None:
        from app.schemas import Storyboard
        from app.services import tts as tts_mod

        in_flight = 0
        peak = 0

        def wav_bytes(seconds: float) -> bytes:
            import io

            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(tts_mod.SAMPLE_RATE)
                w.writeframes(b"\x00\x00" * int(tts_mod.SAMPLE_RATE * seconds))
            return buf.getvalue()

        async def fake_post(self, url, json=None, headers=None):  # noqa: ANN001
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            seconds = 0.1 * (int(json["input"].split()[-1]) + 1)
            return SimpleNamespace(content=wav_bytes(seconds), raise_for_status=lambda: None)

        storyboard = Storyboard.model_construct(
            scenes=[SimpleNamespace(narration=f"scene {i}") for i in range(4)]
        )
        with tempfile.TemporaryDirectory() as tmp:
            svc = tts_mod.TTSService(Settings(openai_api_key="k", elevenlabs_api_key=None))
            with patch("httpx.AsyncClient.post", new=fake_post), patch.object(
                tts_mod.TTSService, "_normalize_to_wav", side_effect=lambda src, dst: Path(src).replace(dst) or dst
            ):
                result = asyncio.run(svc._synthesize_openai(storyboard, Path(tmp)))
        self.assertGreater(peak, 1)
        self.assertEqual([p.name for p in result.scene_audio_paths], [f"scene_{i}.wav" for i in range(4)])
        durations = [round(d - tts_mod.SCENE_PAUSE_SECONDS, 2) for d in result.scene_durations]
        self.assertEqual(durations, [0.1, 0.2, 0.3, 0.4])


if __name__ == "__main__":
    unittest.main()
