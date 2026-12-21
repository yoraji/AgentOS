import time

from app.agent.react.state import ReActState


class StopController:
    def __init__(self, max_iterations: int = 8, max_wall_seconds: float = 150.0) -> None:
        self.max_iterations = max(1, min(10, max_iterations))
        self.max_wall_seconds = max_wall_seconds
        self._started_at = time.monotonic()

    def check(self, state: ReActState) -> str | None:
        if state.iterations >= self.max_iterations:
            return f"max_iterations_reached ({self.max_iterations})"
        if time.monotonic() - self._started_at > self.max_wall_seconds:
            return f"wall_clock_limit_reached ({self.max_wall_seconds}s)"
        if len(state.steps) >= 3:
            last_three = state.steps[-3:]
            # Steps without an action are rejected answers or parse errors; the engine limits those itself.
            if last_three[0].action and all(s.action == last_three[0].action and s.arguments == last_three[0].arguments for s in last_three):
                return f"repeated_action_loop_detected ({last_three[0].action})"
        return None
