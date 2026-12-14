from typing import Any

from pydantic import BaseModel, Field


class ReActDecision(BaseModel):
    thought: str = Field(min_length=1, max_length=1200)
    action: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    final: dict[str, Any] | None = None


class ReActStep(BaseModel):
    index: int
    thought: str
    action: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""
    status: str = "pending"
    latency_ms: float = 0.0


class ReActState(BaseModel):
    task: str
    agent_name: str
    steps: list[ReActStep] = Field(default_factory=list)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    iterations: int = 0
    stop_reason: str | None = None

    def history_text(self, max_steps: int = 8) -> str:
        if not self.steps:
            return "No actions taken yet."
        recent = self.steps[-max_steps:]
        lines: list[str] = []
        for step in recent:
            if step.action:
                lines.append(
                    f"Step {step.index} | Thought: {step.thought}\n"
                    f"Action: {step.action}({step.arguments})\n"
                    f"Observation [{step.status}]: {step.observation}"
                )
            else:
                lines.append(f"Step {step.index} | Final: {step.observation}")
        return "\n\n".join(lines)
