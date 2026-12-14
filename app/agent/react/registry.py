from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel

from app.agent.react.state import ReActState

ToolHandler = Callable[[dict[str, Any], ReActState], Awaitable[dict[str, Any]]]


class ToolDefinition(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
    timeout_seconds: float = 30.0


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: ToolHandler,
        timeout_seconds: float = 30.0,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered")
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
            timeout_seconds=timeout_seconds,
        )

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.args_model.model_json_schema(),
                "timeout_seconds": tool.timeout_seconds,
            }
            for tool in self._tools.values()
        ]
