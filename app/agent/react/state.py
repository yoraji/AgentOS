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
    # The part of ``observation`` that the next observation replaces, e.g. a progress report.
    status_text: str = ""
    status: str = "pending"
    latency_ms: float = 0.0


class ReActState(BaseModel):
    task: str
    agent_name: str
    steps: list[ReActStep] = Field(default_factory=list)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    iterations: int = 0
    stop_reason: str | None = None

    def history_text(self, max_steps: int = 12) -> str:
        if not self.steps:
            return "No actions taken yet."
        recent = self.steps[-max_steps:]
        lines: list[str] = []
        for step in recent:
            observation = step.observation
            if step.status_text and step is not recent[-1]:
                # An old progress report next to the current one reads as if both were true.
                observation = observation.replace(step.status_text, "[older status removed]", 1)
            if step.action:
                lines.append(
                    f"Step {step.index} | Thought: {step.thought}\n"
                    f"Action: {step.action}({step.arguments})\n"
                    f"Observation [{step.status}]: {observation}"
                )
            elif step.status == "rejected":
                lines.append(
                    f"Step {step.index} | You tried to finish, and the final answer was NOT accepted. "
                    f"Your reason was: {step.thought}\nObservation [rejected]: {observation}"
                )
            elif step.status == "error":
                lines.append(f"Step {step.index} | Observation [error]: {observation}")
            else:
                lines.append(f"Step {step.index} | Final: {observation}")
        return "\n\n".join(lines)
