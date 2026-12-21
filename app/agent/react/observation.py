import json

from app.agent.react.executor import ToolResult
from app.agent.react.state import ReActDecision, ReActState, ReActStep


class ObservationHandler:
    def __init__(self, max_observation_chars: int = 1800) -> None:
        self.max_observation_chars = max_observation_chars

    def record(
        self,
        state: ReActState,
        decision: ReActDecision,
        result: ToolResult,
    ) -> ReActStep:
        status = "success" if result.ok else "error"
        status_text = str((result.data or {}).get("status_text") or "")
        if result.ok and result.data is not None:
            summary = result.data.get("summary")
            if summary is None:
                summary = json.dumps(result.data, default=str)
            observation = f"{status_text}\n{summary}" if status_text else str(summary)
        else:
            observation = f"ERROR: {result.error}"

        if len(observation) > self.max_observation_chars:
            observation = observation[: self.max_observation_chars] + "… [truncated; full payload stored in state]"

        step = ReActStep(
            index=len(state.steps) + 1,
            thought=decision.thought,
            action=decision.action,
            arguments=decision.arguments,
            observation=observation,
            status_text=status_text,
            status=status,
            latency_ms=round(result.latency_ms, 1),
        )
        state.steps.append(step)
        state.iterations += 1
        return step
