import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import BaseModel

from app.agent.llm import LLMClient, ProviderError
from app.config import Settings


class Out(BaseModel):
    title: str


def _settings(**extra) -> Settings:
    return Settings(llm_provider="gemini", gemini_api_key="g-key", openai_api_key=None, **extra)


def _run(responses: list[httpx.Response], settings: Settings | None = None):
    """Run one complete_json call against canned responses; returns (result, requests, sleeps)."""
    requests: list[httpx.Request] = []
    queue = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return next(queue)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sleep = AsyncMock()
    with patch.object(LLMClient, "_openai_client", return_value=client), patch("app.agent.llm.asyncio.sleep", sleep):
        try:
            result = asyncio.run(LLMClient(settings or _settings()).complete_json(Out, "sys", "user", max_tokens=500))
        except Exception as exc:  # noqa: BLE001 - returned for assertions
            result = exc
    return result, requests, [c.args[0] for c in sleep.await_args_list]


def _ok(content: str | None = '{"title": "Hi"}') -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "length"}]})


def test_gemini_is_resolved_and_does_not_enable_openai_features():
    s = _settings()
    assert (s.active_llm_provider, s.active_llm_model) == ("gemini", s.gemini_model)
    assert s.openai_api_key is None  # Images and voice look at this key.
    assert Settings(llm_provider="gemini", gemini_api_key=None).active_llm_provider is None
    assert Settings(anthropic_api_key="a", gemini_api_key="g").active_llm_provider == "anthropic"


def test_request_goes_to_google_with_the_gemini_key_and_thinking_headroom():
    result, requests, _ = _run([_ok()])
    assert result == Out(title="Hi")
    assert requests[0].url.host == "generativelanguage.googleapis.com"
    assert requests[0].headers["authorization"] == "Bearer g-key"
    body = json.loads(requests[0].content)
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["max_tokens"] >= 8000


def test_per_minute_limit_waits_as_long_as_google_asks():
    limited = httpx.Response(429, json=[{"error": {"details": [{"retryDelay": "23s"}]}}])
    result, _, sleeps = _run([limited, _ok()])
    assert result == Out(title="Hi")
    assert sleeps == [23.0]


def test_spent_daily_quota_fails_at_once():
    spent = httpx.Response(429, json=[{"error": {"details": [
        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}, {"retryDelay": "5s"}]}}])
    result, requests, sleeps = _run([spent])
    assert isinstance(result, ProviderError) and result.category == "quota_exhausted" and result.status == 429
    assert "PerDay" in result.provider_message  # The provider's own reason is kept for diagnosis.
    assert (len(requests), sleeps) == (1, [])


def test_empty_answer_names_the_reason():
    result, _, _ = _run([_ok(None)])
    assert isinstance(result, RuntimeError)
    assert "finish_reason=length" in str(result)


def test_overloaded_service_is_given_time_to_recover():
    result, _, sleeps = _run([httpx.Response(503)] * 4 + [_ok()])
    assert result == Out(title="Hi")
    assert sleeps == [3.0, 6.0, 12.0, 24.0]


def test_empty_but_finished_answer_is_retried():
    empty = httpx.Response(200, json={"choices": [{"message": {}, "finish_reason": "stop"}]})
    result, requests, _ = _run([empty, _ok()])
    assert result == Out(title="Hi")
    assert len(requests) == 2
