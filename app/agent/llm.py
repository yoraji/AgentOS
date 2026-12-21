"""Provider-agnostic structured-JSON LLM client.

Providers:
- ``anthropic``: Claude via the official ``anthropic`` async SDK (pooled connections,
  built-in retries on 408/409/429/5xx, cached system prompt, effort control).
- ``openai``: any OpenAI-compatible ``/chat/completions`` endpoint over a pooled httpx client.
- ``gemini``: Google's OpenAI-compatible endpoint with its own key, so images and voice never use it.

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


GEMINI_MIN_RETRIES = 4  # The free tier is often briefly overloaded (503); with the waits below this covers ~45 s.
MAX_RATE_LIMIT_WAIT_SECONDS = 65.0  # Free tiers count requests per minute, so one full window is enough.


def _retry_delay(response: httpx.Response, attempt: int, base: float = 0.5) -> float | None:
    """Seconds to wait before retrying, or None when waiting cannot help (daily quota spent)."""
    backoff = min(base * 2**attempt, max(8.0, base * 8))
    if response.status_code != 429:
        return backoff
    if re.search(r"PerDay|per day", response.text):
        return None
    stated = response.headers.get("retry-after", "")
    if not re.fullmatch(r"\d+(?:\.\d+)?", stated):
        # Google states the delay in the body: "retryDelay": "23s".
        match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', response.text)
        stated = match.group(1) if match else ""
    delay = max(backoff, float(stated)) if stated else backoff
    return delay if delay <= MAX_RATE_LIMIT_WAIT_SECONDS else None


class LLMFailureError(RuntimeError):
    """The model is required (ALLOW_OFFLINE_FALLBACK=false) but is not configured or a call failed."""


def _sign_in_error(provider: str | None) -> LLMFailureError:
    names = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
    key = names.get(provider or "", "the API key")
    return LLMFailureError(
        f"Cannot sign in to {provider}: {key} is missing or was refused. Set a valid {key} in .env, "
        "or choose another provider with LLM_PROVIDER (gemini or anthropic)."
    )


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
                "Set ANTHROPIC_API_KEY (or GEMINI_API_KEY with LLM_PROVIDER=gemini) in .env; offline templates are disabled (ALLOW_OFFLINE_FALLBACK=false)."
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
            raise RuntimeError("No LLM provider configured (set ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY)")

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
        import anthropic

        client = self._anthropic_client()
        system = (
            f"{system_prompt}\n\nRespond with a single valid JSON object only - "
            "no prose, no markdown code fences."
        )
        try:
            response = await client.messages.create(
                model=self.settings.anthropic_model,
                # Thinking shares the max_tokens budget; leave headroom above the caller's output cap.
                max_tokens=max(max_tokens * 4, 8000),
                # Stable system prompt is cached across repeated agent calls (prefix match).
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                output_config={"effort": self.settings.anthropic_effort},
                messages=[{"role": "user", "content": user_prompt}],
            )
        except anthropic.AuthenticationError as exc:
            raise _sign_in_error("anthropic") from exc
        except TypeError as exc:
            # Without any credentials the SDK raises a bare TypeError about its "authentication method".
            if "authentication" not in str(exc):
                raise
            raise _sign_in_error("anthropic") from exc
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
        s = self.settings
        retries, backoff_base = s.llm_max_retries, 0.5
        if self.provider == "gemini":
            retries, backoff_base = max(retries, GEMINI_MIN_RETRIES), 3.0
            base_url, api_key, model = s.gemini_base_url, s.gemini_api_key, s.gemini_model
            # Thinking shares the max_tokens budget; leave headroom above the caller's output cap.
            max_tokens = max(max_tokens * 4, 8000)
        else:
            base_url, api_key, model = s.openai_base_url, s.openai_api_key, s.openai_model
        payload = {
            "model": model,
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        client = self._openai_client()
        url = f"{base_url}/chat/completions"
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            delay: float | None = min(backoff_base * 2**attempt, 8.0)
            try:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                text = choice["message"].get("content")
                if text:
                    return text
                reason = choice.get("finish_reason")
                last_exc = RuntimeError(f"{model} returned no text (finish_reason={reason})")
                # An empty answer that claims to be finished is a glitch; a cut-off or blocked one would repeat.
                if reason != "stop" or attempt == retries:
                    raise last_exc
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                # Google answers an invalid key with 400 instead of 401.
                if code == 401 or (code == 400 and "API key not valid" in exc.response.text):
                    raise _sign_in_error(self.provider) from exc
                if not (code in (408, 409, 429) or code >= 500) or attempt == retries:
                    raise
                delay = _retry_delay(exc.response, attempt, backoff_base)
                if delay is None:
                    raise
                last_exc = exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt == retries:
                    raise
                last_exc = exc
            await asyncio.sleep(delay)
        raise RuntimeError(f"{model} request failed") from last_exc
