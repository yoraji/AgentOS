"""Provider-agnostic structured-JSON LLM client.

Providers:
- ``anthropic``: Claude via the official ``anthropic`` async SDK (pooled connections,
  built-in retries on 408/409/429/5xx, cached system prompt, effort control).
- ``openai``: any OpenAI-compatible ``/chat/completions`` endpoint over a pooled httpx client.

Every agent calls ``complete_json``; the contract (validate -> one repair retry) is identical
across providers, so callers never branch on the provider.
"""

import asyncio
import json
import logging
import re
import weakref
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

TModel = TypeVar("TModel", bound=BaseModel)
logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)

# One pooled HTTP/SDK client per (event loop, provider config). Reusing connections avoids a
# TCP+TLS handshake on every agent call; keying by loop keeps asyncio.run() callers safe.
_CLIENTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple, Any]]" = weakref.WeakKeyDictionary()


def _loop_cache() -> dict[tuple, Any]:
    loop = asyncio.get_running_loop()
    cache = _CLIENTS.get(loop)
    if cache is None:
        cache = {}
        _CLIENTS[loop] = cache
    return cache


async def aclose_shared_clients() -> None:
    """Close pooled clients for the current loop (call on app shutdown)."""
    try:
        cache = _CLIENTS.pop(asyncio.get_running_loop(), {})
    except RuntimeError:
        return
    for client in cache.values():
        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close is not None:
            try:
                await close()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1)
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return text[start : end + 1]
    return text


class LLMFailureError(RuntimeError):
    """The model is required (ALLOW_OFFLINE_FALLBACK=false) but is not configured or a call failed."""


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def provider(self) -> str | None:
        return self.settings.active_llm_provider

    @property
    def available(self) -> bool:
        """True when a provider is configured. With offline fallback disabled, a missing provider raises."""
        if self.provider is not None:
            return True
        if not self.settings.allow_offline_fallback:
            raise LLMFailureError(
                f"No LLM provider is configured (LLM_PROVIDER={self.settings.llm_provider!r}). "
                "Set ANTHROPIC_API_KEY in .env; offline templates are disabled (ALLOW_OFFLINE_FALLBACK=false)."
            )
        return False

    def offline_fallback(self, agent: str, exc: BaseException) -> None:
        """Call where an agent would replace a failed model call with offline output.

        Raises ``LLMFailureError`` unless ALLOW_OFFLINE_FALLBACK is on; otherwise logs and returns
        so the caller can fall back.
        """
        if not self.settings.allow_offline_fallback:
            raise LLMFailureError(
                f"{agent}: the {self.provider} call failed ({type(exc).__name__}: {exc}). "
                "Offline fallback is disabled (ALLOW_OFFLINE_FALLBACK=false)."
            ) from exc
        logger.warning("%s fell back to offline output after %s: %s", agent, type(exc).__name__, exc)

    async def complete_json(
        self,
        schema: type[TModel],
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.8,
        max_tokens: int = 2400,
        preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> TModel:
        provider = self.provider
        if provider is None:
            raise RuntimeError("No LLM provider configured (set ANTHROPIC_API_KEY or OPENAI_API_KEY)")

        def validate(raw_text: str) -> TModel:
            data = json.loads(_extract_json_text(raw_text))
            if preprocess is not None and isinstance(data, dict):
                data = preprocess(data)
            return schema.model_validate(data)

        call = self._call_anthropic if provider == "anthropic" else self._call_openai
        raw = await call(system_prompt, user_prompt, temperature, max_tokens)
        try:
            return validate(raw)
        except (json.JSONDecodeError, ValidationError) as first_error:
            repair_prompt = (
                f"{user_prompt}\n\nYour previous output failed schema validation:\n{first_error}\n"
                f"Previous output:\n{raw[:2000]}\nReturn corrected valid JSON only."
            )
            repaired = await call(system_prompt, repair_prompt, temperature, max_tokens)
            return validate(repaired)

    # ------------------------------------------------------------------ Claude
    def _anthropic_client(self) -> Any:
        import anthropic

        key = ("anthropic", self.settings.anthropic_api_key, self.settings.llm_timeout_seconds, self.settings.llm_max_retries)
        cache = _loop_cache()
        client = cache.get(key)
        if client is None:
            kwargs: dict[str, Any] = {
                "timeout": self.settings.llm_timeout_seconds,
                "max_retries": self.settings.llm_max_retries,
            }
            if self.settings.anthropic_api_key:
                kwargs["api_key"] = self.settings.anthropic_api_key
            client = anthropic.AsyncAnthropic(**kwargs)
            cache[key] = client
        return client

    async def _call_anthropic(self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int) -> str:
        # Current Claude models reject sampling params (temperature/top_p), so `temperature` is
        # intentionally unused here; depth/speed is governed by ANTHROPIC_EFFORT instead.
        del temperature
        client = self._anthropic_client()
        system = (
            f"{system_prompt}\n\nRespond with a single valid JSON object only - "
            "no prose, no markdown code fences."
        )
        response = await client.messages.create(
            model=self.settings.anthropic_model,
            # Thinking shares the max_tokens budget; leave headroom above the caller's output cap.
            max_tokens=max(max_tokens * 4, 8000),
            # Stable system prompt is cached across repeated agent calls (prefix match).
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": self.settings.anthropic_effort},
            messages=[{"role": "user", "content": user_prompt}],
        )
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise RuntimeError(f"Claude declined the request (category={category})")
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text.strip():
            raise RuntimeError(f"Claude returned no text (stop_reason={response.stop_reason})")
        return text

    # ------------------------------------------------------------------ OpenAI-compatible
    def _openai_client(self) -> httpx.AsyncClient:
        key = ("openai", self.settings.openai_base_url, self.settings.llm_timeout_seconds)
        cache = _loop_cache()
        client = cache.get(key)
        if client is None:
            client = httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds)
            cache[key] = client
        return client

    async def _call_openai(self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int) -> str:
        payload = {
            "model": self.settings.openai_model,
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        client = self._openai_client()
        url = f"{self.settings.openai_base_url}/chat/completions"
        last_exc: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if not (code in (408, 409, 429) or code >= 500) or attempt == self.settings.llm_max_retries:
                    raise
                last_exc = exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt == self.settings.llm_max_retries:
                    raise
                last_exc = exc
            await asyncio.sleep(min(0.5 * 2**attempt, 8.0))
        raise RuntimeError("OpenAI request failed") from last_exc
