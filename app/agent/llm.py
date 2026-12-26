"""Provider-agnostic structured-JSON LLM client.

Providers:
- ``anthropic``: Claude via the official ``anthropic`` async SDK (pooled connections,
  built-in retries on 408/409/429/5xx, cached system prompt, effort control).
- ``openai``: any OpenAI-compatible ``/chat/completions`` endpoint over a pooled httpx client.
- ``gemini``: Google's OpenAI-compatible endpoint with its own key, so images and voice never use it.
- ``groq`` / ``openrouter`` / ``mistral``: free OpenAI-compatible endpoints, normally configured as fallbacks.

``LLM_FALLBACK_PROVIDERS`` lists providers tried in order when the main one is unavailable (location refused,
outage, rate limit, spent quota). A request a provider rejects as invalid is never moved to another provider.

Every agent calls ``complete_json``; the contract (validate -> one repair retry) is identical
across providers, so callers never branch on the provider.
"""

import asyncio
import json
import logging
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, TypeVar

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


GROQ_TOKENS_PER_MINUTE = 8000  # Every free Groq chat model (read from x-ratelimit-limit-tokens, 23 Dec 2026).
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


ProviderErrorCategory = Literal[
    "invalid_request",  # The provider rejected the request itself (HTTP 400/404/422): retrying the same request is useless.
    "authentication",  # Missing, invalid or unauthorised key (401/403, or Google's 400 "API key not valid").
    "rate_limit",  # 429 that a bounded wait did not cure.
    "quota_exhausted",  # 429 for a daily quota: waiting minutes cannot help.
    "server",  # 5xx, 408 or 409 after bounded retries.
    "timeout",
    "network",
    "empty_response",  # 200 without any text.
    "malformed_response",  # 200 whose body is not the documented shape.
    # Google's HTTP 400 FAILED_PRECONDITION "User location is not supported". Seen intermittently on one machine and key
    # (23 Dec 2026): never retried at the same provider, but another eligible provider may take the call.
    "location_unsupported",
    "request_too_large",  # HTTP 413: larger than this provider's (free-tier) limit; a provider with more room may take it.
]
_RETRYABLE: set[str] = {"rate_limit", "server", "timeout", "network", "empty_response", "malformed_response"}
# Failures that say "this provider, now" rather than "this request": the next provider in the chain is tried.
# invalid_request is absent on purpose: a malformed request would fail at every provider.
_FAILOVER: set[str] = _RETRYABLE | {"location_unsupported", "quota_exhausted", "authentication", "request_too_large"}
# A provider that failed like this goes to the end of the order for a while, so every call does not pay for it again.
_COOLDOWN: set[str] = {"location_unsupported", "quota_exhausted", "rate_limit", "server", "timeout", "network",
                       "authentication"}


class ProviderError(LLMFailureError):
    """One classified model-provider failure. Carries what is needed to diagnose it, never a key or header value."""

    def __init__(
        self, category: ProviderErrorCategory, provider: str | None, model: str | None, message: str,
        status: int | None = None, latency_ms: float | None = None, attempts: int = 1,
    ) -> None:
        self.category, self.provider, self.model, self.status = category, provider, model, status
        self.provider_message, self.latency_ms, self.attempts = message, latency_ms, attempts
        where = f"{provider} {model}".strip()
        code = f" HTTP {status}" if status else ""
        super().__init__(f"{where} {category}{code} after {attempts} attempt(s): {message}")

    @property
    def retryable(self) -> bool:
        return self.category in _RETRYABLE

    @property
    def failover(self) -> bool:
        """Another provider may succeed where this one failed."""
        return self.category in _FAILOVER

    def details(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "model": self.model, "category": self.category, "status": self.status,
            "message": self.provider_message, "latency_ms": self.latency_ms, "attempts": self.attempts,
        }


def _redact(text: str, *secrets: str | None) -> str:
    """Remove key values and credential-looking tokens from provider text before it is logged or stored."""
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)(bearer\s+)[\w\-.~+/]+=*", r"\1[redacted]", text)
    return re.sub(r"(?i)((?:api[_-]?)?key[=:]\s*)[\w\-]{8,}", r"\1[redacted]", text)


def provider_message(response: httpx.Response, *secrets: str | None) -> str:
    """The provider's own explanation of an error, from its JSON body (Google and OpenAI shapes), redacted."""
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if isinstance(body, list) and body:
        body = body[0]
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        parts = [str(error.get(k)) for k in ("status", "code", "type", "message") if error.get(k)]
        # Google's quota errors may carry only "details" (quota ID, retry delay): keep those rather than nothing.
        text = ": ".join(dict.fromkeys(parts)) or json.dumps(error)[:600]
    else:
        text = response.text
    return _redact(" ".join(text.split())[:600], *secrets) or f"HTTP {response.status_code} with an empty body"


def _http_category(response: httpx.Response) -> ProviderErrorCategory:
    code = response.status_code
    if code == 400 and re.search(r"location is not supported", response.text, re.I):
        return "location_unsupported"
    if code == 413:
        return "request_too_large"
    if code == 400 and "json_validate_failed" in response.text:
        # Groq checks JSON mode on its side. Live (23 Dec 2026): gpt-oss spent its token budget on reasoning and the
        # answer was cut off. That is a bad answer, not a bad request: retry with more room, or try the next provider.
        return "malformed_response"
    if code in (401, 403) or (code == 400 and "API key not valid" in response.text):
        return "authentication"
    if code == 429 and "Request too large" in response.text:
        # Groq: one request asks for more than the per-minute cap (live: qwen's 1,000 output tokens a minute). Waiting
        # never helps, so move on to the next provider at once.
        return "request_too_large"
    if code == 402:
        # Payment required: no plan or budget on the account (live, 23 Dec 2026: Mistral before the free plan was
        # chosen). Waiting never helps, but the next provider may answer.
        return "quota_exhausted"
    if code == 429:
        return "quota_exhausted" if re.search(r"PerDay|per day", response.text) else "rate_limit"
    if code in (408, 409) or code >= 500:
        return "server"
    return "invalid_request"


def _exhausted(failures: list["ProviderError"]) -> "ProviderError":
    """The error to raise when the chain is spent: the last failure, naming every provider that was tried."""
    last = failures[-1]
    if len(failures) == 1:
        return last
    tried = "; ".join(f"{f.provider} {f.category}" + (f" (HTTP {f.status})" if f.status else "") for f in failures)
    return ProviderError(last.category, last.provider, last.model,
                         f"All {len(failures)} configured providers failed ({tried}). Last: {last.provider_message}",
                         last.status, last.latency_ms, sum(f.attempts for f in failures))


def _sign_in_error(provider: str | None, model: str | None = None, status: int | None = None) -> ProviderError:
    names = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY",
             "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY",
             "mistral": "MISTRAL_API_KEY"}
    key = names.get(provider or "", "the API key")
    return ProviderError(
        "authentication", provider, model,
        f"Cannot sign in to {provider}: {key} is missing or was refused. Set a valid {key} in .env, "
        "or choose another provider with LLM_PROVIDER (gemini or anthropic).",
        status=status,
    )


class ProviderHealth:
    """Process-wide record of how each text provider has been answering. Shown in Settings; orders the chain."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {}

    def _entry(self, provider: str) -> dict[str, Any]:
        return self._state.setdefault(provider, {
            "calls": 0, "failures": 0, "consecutive_failures": 0, "last_ok_at": None, "last_error": None,
            "cooling_until": 0.0,
        })

    def ok(self, provider: str) -> None:
        with self._lock:
            e = self._entry(provider)
            e["calls"] += 1
            e["consecutive_failures"], e["cooling_until"], e["last_ok_at"] = 0, 0.0, time.time()

    def failed(self, provider: str, error: "ProviderError", cooldown: float) -> None:
        with self._lock:
            e = self._entry(provider)
            e["calls"] += 1
            e["failures"] += 1
            e["consecutive_failures"] += 1
            e["last_error"] = {**error.details(), "at": time.time()}
            if error.category in _COOLDOWN:
                e["cooling_until"] = time.monotonic() + cooldown

    def cooling(self, provider: str) -> bool:
        with self._lock:
            return self._state.get(provider, {}).get("cooling_until", 0.0) > time.monotonic()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            now = time.monotonic()
            return {p: {**{k: v for k, v in e.items() if k != "cooling_until"},
                        "cooling_down_seconds": max(0.0, round(e["cooling_until"] - now, 1))}
                    for p, e in self._state.items()}

    def reset(self) -> None:
        with self._lock:
            self._state.clear()


PROVIDER_HEALTH = ProviderHealth()


class ProviderLedger:
    """Which provider actually answered each ``complete_json`` call while a ledger is open.

    Observation only: recording never changes which provider is tried, how often, or what is raised. A ledger is
    opened with ``record_provider_calls()`` and is shared by every ``LLMClient`` (and every asyncio task started)
    inside that block, so one investigation's judge, engine and synthesis calls all land in one place.

    Each call is one entry with every provider request it made (one per provider tried, in order):
    ``requested_provider`` is the configured main provider, ``answered_by`` the one that returned the answer.
    """

    def __init__(self, parent: "ProviderLedger | None" = None) -> None:
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.parent = parent  # An enclosing ledger (e.g. a benchmark around an investigation) sees the calls too.

    def add(self, call: dict[str, Any]) -> None:
        with self._lock:
            # Own copies: a record in this ledger never shares a mutable list with the enclosing ledger's record.
            self.calls.append({**call, "requests": [dict(r) for r in call["requests"]], "call": len(self.calls) + 1})
        if self.parent is not None:
            self.parent.add(call)

    def summary(self) -> dict[str, Any]:
        """Totals from what happened, never from configuration. A request is one provider tried for one call."""
        with self._lock:
            calls = list(self.calls)
        by_provider: dict[str, dict[str, Any]] = {}
        for call in calls:
            for req in call["requests"]:
                row = by_provider.setdefault(req["provider"], {
                    "requests": 0, "succeeded": 0, "failed": 0, "http_attempts": 0, "latency_ms": 0.0,
                    "error_categories": {}})
                row["requests"] += 1
                row["succeeded" if req["ok"] else "failed"] += 1
                row["http_attempts"] += req["attempts"]
                row["latency_ms"] = round(row["latency_ms"] + req["latency_ms"], 1)
                if req["error_category"]:
                    cats = row["error_categories"]
                    cats[req["error_category"]] = cats.get(req["error_category"], 0) + 1
        return {
            "logical_calls": len(calls),
            "total_requests": sum(len(c["requests"]) for c in calls),
            "succeeded_calls": sum(c["ok"] for c in calls),
            "failed_calls": sum(not c["ok"] for c in calls),
            "failovers": sum(len(c["requests"]) - 1 for c in calls),
            "calls_answered_after_failover": sum(c["ok"] and c["failover"] for c in calls),
            "total_latency_ms": round(sum(r["latency_ms"] for c in calls for r in c["requests"]), 1),
            "answered_by": {p: n for p in by_provider
                            if (n := sum(c["answered_by"] == p for c in calls))},
            "by_provider": by_provider,
        }

    def report(self) -> dict[str, Any]:
        with self._lock:
            calls = [{**c, "requests": [dict(r) for r in c["requests"]]} for c in self.calls]
        return {"summary": self.summary(), "calls": calls}


_LEDGER: ContextVar[ProviderLedger | None] = ContextVar("llm_provider_ledger", default=None)
# HTTP attempts made by the provider request now running in this task (retries included); None when nobody counts.
_ATTEMPTS: ContextVar[list[int] | None] = ContextVar("llm_provider_attempts", default=None)


@contextmanager
def record_provider_calls(ledger: ProviderLedger | None = None) -> Iterator[ProviderLedger]:
    """Record every model call made inside the block (see ``ProviderLedger``).

    A nested block gets its own ledger, and its calls are recorded in the enclosing ledger as well.
    """
    ledger = ledger or ProviderLedger(parent=_LEDGER.get())
    token = _LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _LEDGER.reset(token)


def _count_attempt() -> None:
    counter = _ATTEMPTS.get()
    if counter is not None:
        counter[0] += 1


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        # The provider and model that answered this client's most recent call (for traces and reports).
        self.last_provider: str | None = None
        self.last_model: str | None = None

    @property
    def providers(self) -> list[str]:
        """Main provider first, then fallbacks; providers that just failed are moved to the end, not dropped."""
        chain = self.settings.llm_provider_chain
        return [p for p in chain if not PROVIDER_HEALTH.cooling(p)] + [p for p in chain if PROVIDER_HEALTH.cooling(p)]

    @property
    def provider(self) -> str | None:
        return self.settings.active_llm_provider

    @property
    def available(self) -> bool:
        """True when a provider is configured. With offline fallback disabled, a missing provider raises."""
        if self.provider is not None or self.settings.llm_provider_chain:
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
            if isinstance(exc, ProviderError):
                # Keep the classification, so the ReAct engine can stop and preserve the partial investigation.
                raise ProviderError(
                    exc.category, exc.provider, exc.model, f"{agent}: {exc.provider_message}", exc.status,
                    exc.latency_ms, exc.attempts,
                ) from exc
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
        chain = self.providers
        if not chain:
            raise RuntimeError("No LLM provider configured (set ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY)")
        failures: list[ProviderError] = []
        ledger = _LEDGER.get()
        requests: list[dict[str, Any]] = []

        def record(answered_by: str | None, error: BaseException | None) -> None:
            if ledger is None:
                return
            last = requests[-1] if requests else {}
            ledger.add({
                "schema": getattr(schema, "__name__", str(schema)),
                "requested_provider": (self.settings.llm_provider_chain or [None])[0],
                "answered_by": answered_by,
                "model": self.settings.model_for(answered_by) if answered_by else last.get("model"),
                "ok": error is None,
                "failover": len(requests) > 1,
                "attempts": sum(r["attempts"] for r in requests),
                "latency_ms": round(sum(r["latency_ms"] for r in requests), 1),
                "error_category": None if error is None else last.get("error_category"),
                "requests": requests,
            })

        for index, provider in enumerate(chain):
            attempts = [0]
            attempts_token = _ATTEMPTS.set(attempts)
            started = time.monotonic()

            def note(error: BaseException | None) -> None:
                if isinstance(error, ProviderError):
                    category, status, tried = error.category, error.status, attempts[0] or error.attempts
                elif error is None:
                    category, status, tried = None, None, attempts[0] or 1
                else:  # Not a provider failure (e.g. the answer failed schema validation twice): never failed over.
                    category = "cancelled" if isinstance(error, asyncio.CancelledError) else (
                        "invalid_output" if isinstance(error, ValueError) else type(error).__name__)
                    status, tried = None, attempts[0] or 1
                requests.append({
                    "provider": provider, "model": self.settings.model_for(provider), "ok": error is None,
                    "attempts": tried, "latency_ms": round((time.monotonic() - started) * 1000, 1),
                    "error_category": category, "status": status,
                })

            try:
                result = await self._complete_with(provider, schema, system_prompt, user_prompt, temperature, max_tokens,
                                                   preprocess)
            except ProviderError as exc:
                note(exc)
                PROVIDER_HEALTH.failed(provider, exc, self.settings.llm_provider_cooldown_seconds)
                failures.append(exc)
                if not exc.failover or index == len(chain) - 1:
                    record(None, exc)
                    raise _exhausted(failures) from exc
                logger.warning("LLM provider %s unavailable (%s); trying %s", provider, exc.category, chain[index + 1])
                continue
            except BaseException as exc:
                note(exc)
                record(None, exc)
                raise
            finally:
                _ATTEMPTS.reset(attempts_token)
            note(None)
            record(provider, None)
            PROVIDER_HEALTH.ok(provider)
            self.last_provider, self.last_model = provider, self.settings.model_for(provider)
            return result
        raise AssertionError("unreachable: the last provider always returns or raises")

    async def _complete_with(
        self, provider: str, schema: type[TModel], system_prompt: str, user_prompt: str, temperature: float,
        max_tokens: int, preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None,
    ) -> TModel:
        def validate(raw_text: str) -> TModel:
            data = json.loads(_extract_json_text(raw_text))
            if preprocess is not None and isinstance(data, dict):
                data = preprocess(data)
            return schema.model_validate(data)

        async def call(system: str, user: str, temp: float, tokens: int) -> str:
            if provider == "anthropic":
                return await self._call_anthropic(system, user, temp, tokens)
            return await self._call_openai(system, user, temp, tokens, provider=provider)

        raw = await call(system_prompt, user_prompt, temperature, max_tokens)
        try:
            return validate(raw)
        except ValueError as first_error:  # JSONDecodeError and ValidationError are ValueErrors; so is a preprocess check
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

        _count_attempt()  # One per request: the SDK's own retries are not visible here.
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
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise _sign_in_error("anthropic", self.settings.anthropic_model, getattr(exc, "status_code", None)) from exc
        except TypeError as exc:
            # Without any credentials the SDK raises a bare TypeError about its "authentication method".
            if "authentication" not in str(exc):
                raise
            raise _sign_in_error("anthropic") from exc
        except anthropic.APIError as exc:
            # The SDK has already retried 408/409/429/5xx; classify what is left so callers can act on it.
            status = getattr(exc, "status_code", None)
            if isinstance(exc, anthropic.APITimeoutError):
                category: ProviderErrorCategory = "timeout"
            elif isinstance(exc, anthropic.APIConnectionError):
                category = "network"
            elif status == 429:
                category = "rate_limit"
            elif status is not None and (status >= 500 or status in (408, 409)):
                category = "server"
            else:
                category = "invalid_request"
            message = _redact(str(getattr(exc, "message", exc)), self.settings.anthropic_api_key)[:600]
            raise ProviderError(
                category, "anthropic", self.settings.anthropic_model, message, status=status,
                attempts=self.settings.llm_max_retries + 1,
            ) from exc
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

    async def _call_openai(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int, *, provider: str | None = None,
    ) -> str:
        s = self.settings
        provider = provider or self.provider
        retries, backoff_base = s.llm_max_retries, 0.5
        extra: dict[str, Any] = {}
        json_mode = True
        if provider == "gemini":
            retries, backoff_base = max(retries, GEMINI_MIN_RETRIES), 3.0
            base_url, api_key, model = s.gemini_base_url, s.gemini_api_key, s.gemini_model
            # Thinking shares the max_tokens budget; leave headroom above the caller's output cap.
            max_tokens = max(max_tokens * 4, 8000)
        elif provider == "groq":
            # gpt-oss reasons before it answers, and the reasoning shares max_tokens: without headroom long answers were
            # cut off (json_validate_failed). Groq's free tier also counts prompt + max_tokens against 8,000 tokens a
            # minute, so the headroom is capped to keep one request inside that window.
            base_url, api_key, model = s.groq_base_url, s.groq_api_key, s.groq_model
            prompt_tokens = (len(system_prompt) + len(user_prompt)) // 3
            max_tokens = max(max_tokens, min(max_tokens + 1000, GROQ_TOKENS_PER_MINUTE - 400 - prompt_tokens))
            if s.groq_reasoning_effort:
                extra["reasoning_effort"] = s.groq_reasoning_effort
            # No JSON mode: Groq validates it on its side and rejects the whole answer with HTTP 400 (live benchmark,
            # 23 Dec 2026, octopus case), with no repair possible. Our own parser and one-shot repair do the check.
            json_mode = False
        elif provider == "openrouter":
            base_url, api_key, model = s.openrouter_base_url, s.openrouter_api_key, s.openrouter_model
            max_tokens = max(max_tokens * 2, 4000)  # Free routes may pick a reasoning model.
        elif provider == "mistral":
            # Plain chat model with JSON mode; the free plan's 1 request/second limit comes back as 429 and is retried.
            base_url, api_key, model = s.mistral_base_url, s.mistral_api_key, s.mistral_model
        else:
            base_url, api_key, model = s.openai_base_url, s.openai_api_key, s.openai_model
        payload = {
            "model": model,
            **({"response_format": {"type": "json_object"}} if json_mode else {}),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        client = self._openai_client()
        url = f"{base_url}/chat/completions"
        started = time.monotonic()

        def fail(category: ProviderErrorCategory, message: str, attempt: int, status: int | None = None) -> ProviderError:
            return ProviderError(
                category, provider, model, message, status=status,
                latency_ms=round((time.monotonic() - started) * 1000, 1), attempts=attempt + 1,
            )

        for attempt in range(retries + 1):
            delay: float | None = min(backoff_base * 2**attempt, 8.0)
            last = attempt == retries
            _count_attempt()
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                error = fail("timeout", f"No answer within {s.llm_timeout_seconds:g}s ({type(exc).__name__})", attempt)
            except httpx.TransportError as exc:
                error = fail("network", f"{type(exc).__name__}: {_redact(str(exc), api_key)[:300]}", attempt)
            else:
                try:
                    response.raise_for_status()
                    status_error = None
                except httpx.HTTPStatusError as exc:
                    status_error = exc
                if status_error is not None:
                    category = _http_category(response)
                    message = provider_message(response, api_key)
                    if category == "authentication":
                        raise _sign_in_error(provider, model, response.status_code) from fail(category, message, attempt, response.status_code)
                    error = fail(category, message, attempt, response.status_code)
                    if category == "malformed_response" and response.status_code == 400:
                        # The answer was cut off inside the provider's JSON check: give the next attempt more room.
                        payload["max_tokens"] = int(payload["max_tokens"]) * 2
                    if error.retryable and not last:
                        delay = _retry_delay(response, attempt, backoff_base)
                        if delay is None:  # A daily quota: waiting cannot help.
                            error = fail("quota_exhausted", message, attempt, response.status_code)
                else:
                    try:
                        choice = response.json()["choices"][0]
                        text = choice["message"].get("content")
                        reason = choice.get("finish_reason")
                    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                        error = fail("malformed_response", f"Unexpected response shape ({type(exc).__name__}): "
                                     f"{_redact(response.text[:200], api_key)}", attempt, response.status_code)
                    else:
                        if text:
                            return text
                        error = fail("empty_response", f"{model} returned no text (finish_reason={reason})", attempt)
                        # An empty answer that claims to be finished is a glitch; a cut-off or blocked one would repeat.
                        if reason != "stop":
                            raise error
            logger.warning(
                "LLM call failed provider=%s model=%s attempt=%d/%d category=%s status=%s message=%s",
                provider, model, attempt + 1, retries + 1, error.category, error.status, error.provider_message[:300],
            )
            if not error.retryable or last or delay is None:
                raise error
            await asyncio.sleep(delay)
        raise AssertionError("unreachable: the last attempt always returns or raises")
