import asyncio
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.agent.llm import LLMFailureError
from app.agent.react.registry import ToolRegistry
from app.agent.react.state import ReActState


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] | None
    error: str | None
    latency_ms: float


class ToolExecutor:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    async def execute(self, tool_name: str, raw_args: dict[str, Any], state: ReActState) -> ToolResult:
        start = time.monotonic()
        tool = self.registry.get(tool_name)
        if tool is None:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Unauthorized or unknown tool '{tool_name}'. Only registered tools may be called.",
                latency_ms=0.0,
            )

        try:
            validated = tool.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Invalid arguments for '{tool_name}': {exc.errors(include_url=False)}",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        try:
            data = await asyncio.wait_for(
                tool.handler(validated.model_dump(), state),
                timeout=tool.timeout_seconds,
            )
            return ToolResult(
                ok=True,
                data=data,
                error=None,
                latency_ms=(time.monotonic() - start) * 1000,
            )
        except TimeoutError:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s.",
                latency_ms=(time.monotonic() - start) * 1000,
            )
        except LLMFailureError:
            raise  # A required model is down; that must stop the run, not look like a failed search.
        except Exception as exc:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Tool '{tool_name}' failed: {type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - start) * 1000,
            )
