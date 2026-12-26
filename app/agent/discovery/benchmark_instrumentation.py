"""Measurement for benchmark runs only: model calls by research stage and provider failures by category.

Nothing here changes what the agent does. ``instrument()`` wraps three ``LLMClient`` methods for the duration of a
``with`` block, counts, calls the original, and restores the originals afterwards; failed HTTP attempts and failovers
are read from the warnings ``app.agent.llm`` already logs. Production code never imports this module.

What is counted:
- ``logical_calls``: ``complete_json`` calls, by stage. One stage per call site (see ``STAGE_BY_SCHEMA``).
- ``provider_requests``: requests sent to a provider (``_call_openai`` / ``_call_anthropic``). Exceeds the logical
  count by schema-repair retries and failovers; HTTP retries inside one request are ``failed_attempts``.
- ``failed_attempts``: failed HTTP attempts, by error category (timeouts, 429, 503 ...), whether or not a later
  attempt succeeded.
- ``final_failures``: ``complete_json`` calls that raised ``ProviderError`` after every attempt, by category.
- ``failovers``: switches from one provider to the next ("gemini->groq").
"""

import inspect
import logging
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel, Field

from app.agent.llm import LLMClient, ProviderError

# The response schema identifies the call site: each research stage asks for its own schema.
STAGE_BY_SCHEMA = {
    "ReActDecision": "agent_decision",
    "ScreenResponse": "judge_screen",
    "EvidenceReview": "judge_review",
    "FocusVerdict": "judge_answering",
    "SynthesisDraft": "synthesis",
    "PreflightReply": "preflight",
}
# FocusVerdict serves three checks; the innermost of these callers names the stage.
_ANSWERING_CALLERS = {"_confirm_topic": "judge_confirm_topic", "_confirm": "judge_confirm", "_focus": "judge_focus"}
_LOGGER = "app.agent.llm"


class CallStats(BaseModel):
    logical_calls: dict[str, int] = Field(default_factory=dict)
    provider_requests: dict[str, int] = Field(default_factory=dict)
    answered_by: dict[str, int] = Field(default_factory=dict)
    failed_attempts: dict[str, int] = Field(default_factory=dict)
    final_failures: dict[str, int] = Field(default_factory=dict)
    failovers: dict[str, int] = Field(default_factory=dict)

    @property
    def total_logical_calls(self) -> int:
        return sum(self.logical_calls.values())

    @property
    def total_provider_requests(self) -> int:
        return sum(self.provider_requests.values())


class _Counter:
    def __init__(self) -> None:
        self.logical: Counter[str] = Counter()
        self.requests: Counter[str] = Counter()
        self.answered: Counter[str] = Counter()
        self.failed_attempts: Counter[str] = Counter()
        self.final_failures: Counter[str] = Counter()
        self.failovers: Counter[str] = Counter()

    def stats(self) -> CallStats:
        return CallStats(
            logical_calls=dict(self.logical), provider_requests=dict(self.requests), answered_by=dict(self.answered),
            failed_attempts=dict(self.failed_attempts), final_failures=dict(self.final_failures),
            failovers=dict(self.failovers),
        )


def stage_of(schema: type[Any], frame: Any = None) -> str:
    """The research stage a ``complete_json`` call belongs to, from its schema and, for shared schemas, its caller."""
    name = getattr(schema, "__name__", str(schema))
    stage = STAGE_BY_SCHEMA.get(name, f"other:{name}")
    if stage != "judge_answering":
        return stage
    while frame is not None:  # Awaited coroutines are chained through f_back while they run.
        found = _ANSWERING_CALLERS.get(frame.f_code.co_name)
        if found:
            return found
        frame = frame.f_back
    return stage


class _LogTap(logging.Handler):
    """Reads the failure warnings llm.py already writes; their arguments are positional and stable."""

    def __init__(self, counter: _Counter) -> None:
        super().__init__(level=logging.WARNING)
        self.counter = counter

    def emit(self, record: logging.LogRecord) -> None:
        args = record.args if isinstance(record.args, tuple) else ()
        if str(record.msg).startswith("LLM call failed") and len(args) >= 5:
            self.counter.failed_attempts[str(args[4])] += 1
        elif str(record.msg).startswith("LLM provider %s unavailable") and len(args) >= 3:
            self.counter.failovers[f"{args[0]}->{args[2]}"] += 1


@contextmanager
def instrument() -> Iterator[_Counter]:
    """Count model calls and provider failures inside the block. Not re-entrant; benchmark runs are sequential."""
    counter = _Counter()
    originals = {name: getattr(LLMClient, name) for name in ("complete_json", "_call_openai", "_call_anthropic")}

    async def complete_json(self: LLMClient, schema: type[Any], *args: Any, **kwargs: Any) -> Any:
        counter.logical[stage_of(schema, inspect.currentframe())] += 1
        try:
            result = await originals["complete_json"](self, schema, *args, **kwargs)
        except ProviderError as exc:
            counter.final_failures[exc.category] += 1
            raise
        if self.last_provider:
            counter.answered[self.last_provider] += 1
        return result

    async def call_openai(self: LLMClient, *args: Any, **kwargs: Any) -> str:
        counter.requests[str(kwargs.get("provider", "openai"))] += 1
        return await originals["_call_openai"](self, *args, **kwargs)

    async def call_anthropic(self: LLMClient, *args: Any, **kwargs: Any) -> str:
        counter.requests["anthropic"] += 1
        return await originals["_call_anthropic"](self, *args, **kwargs)

    tap = _LogTap(counter)
    logger = logging.getLogger(_LOGGER)
    LLMClient.complete_json = complete_json  # type: ignore[method-assign]
    LLMClient._call_openai = call_openai  # type: ignore[method-assign]
    LLMClient._call_anthropic = call_anthropic  # type: ignore[method-assign]
    logger.addHandler(tap)
    try:
        yield counter
    finally:
        for name, method in originals.items():
            setattr(LLMClient, name, method)
        logger.removeHandler(tap)
