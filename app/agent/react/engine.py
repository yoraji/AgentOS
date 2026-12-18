from collections.abc import Callable
from typing import Any, Protocol

from pydantic import ValidationError

from app.agent.llm import LLMClient
from app.agent.react.context import ContextBuilder
from app.agent.react.executor import ToolExecutor
from app.agent.react.observation import ObservationHandler
from app.agent.react.registry import ToolRegistry
from app.agent.react.state import ReActDecision, ReActState, ReActStep
from app.agent.react.stop import StopController
from app.config import Settings, get_settings

ReActEventCallback = Callable[[str, dict[str, Any]], None]
CancelCheck = Callable[[], bool]


class ExecutionCancelledError(Exception):
    """Raised when a cooperative cancellation flag is observed between bounded steps."""


class ReActPolicy(Protocol):
    def decide(self, state: ReActState) -> ReActDecision: ...


class ReActEngine:
    def __init__(
        self,
        registry: ToolRegistry,
        settings: Settings | None = None,
        policy: ReActPolicy | None = None,
        max_iterations: int = 8,
        system_template: str | None = None,
        on_event: ReActEventCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)
        self.registry = registry
        self.executor = ToolExecutor(registry)
        self.observations = ObservationHandler()
        self.context = ContextBuilder(registry, system_template=system_template)
        self.policy = policy
        self.max_iterations = max_iterations
        self.on_event = on_event
        self.cancel_check = cancel_check

    def _emit(self, callback: ReActEventCallback | None, event_type: str, data: dict[str, Any]) -> None:
        if callback is None:
            return
        try:
            callback(event_type, data)
        except Exception:
            pass

    async def run(
        self,
        agent_name: str,
        task: str,
        initial_artifacts: dict | None = None,
        *,
        on_event: ReActEventCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> ReActState:
        emit_cb = on_event or self.on_event
        should_cancel = cancel_check or self.cancel_check
        state = ReActState(task=task, agent_name=agent_name, artifacts=initial_artifacts or {})
        stop = StopController(max_iterations=self.max_iterations)
        llm_failures = 0
        self._emit(
            emit_cb,
            "agent.started",
            {
                "agent_name": agent_name,
                "task_summary": task[:300],
                "max_iterations": stop.max_iterations,
                "decision_mode": "llm" if self.llm.available else ("deterministic_policy" if self.policy else "none"),
            },
        )

        try:
            while True:
                if should_cancel is not None and should_cancel():
                    state.stop_reason = "cancelled_by_user"
                    self._emit(emit_cb, "execution.stopped", {"agent_name": agent_name, "stop_reason": state.stop_reason})
                    raise ExecutionCancelledError(f"{agent_name} cancelled cooperatively")

                stop_reason = stop.check(state)
                if stop_reason:
                    state.stop_reason = stop_reason
                    self._emit(emit_cb, "execution.stopped", {"agent_name": agent_name, "stop_reason": stop_reason})
                    break

                if self.llm.available and llm_failures < 2:
                    try:
                        decision = await self.llm.complete_json(
                            ReActDecision,
                            self.context.system_prompt(agent_name),
                            self.context.user_prompt(state),
                            temperature=0.3,
                            max_tokens=1400,
                        )
                    except (ValidationError, ValueError, KeyError) as exc:
                        # complete_json already retried once with a repair prompt; this is a real failure.
                        self.llm.offline_fallback(f"ReAct {agent_name}", exc)
                        llm_failures += 1
                        state.steps.append(
                            ReActStep(
                                index=len(state.steps) + 1,
                                thought="The LLM returned an invalid decision format.",
                                status="error",
                                observation=f"Decision parse error: {exc}",
                            )
                        )
                        self._emit(
                            emit_cb,
                            "agent.decision_recorded",
                            {
                                "agent_name": agent_name,
                                "iteration": len(state.steps),
                                "status": "error",
                                "decision_summary": "The LLM returned an invalid decision format.",
                                "error": str(exc)[:500],
                            },
                        )
                        continue
                elif self.policy is not None:
                    decision = self.policy.decide(state)
                else:
                    state.stop_reason = "no_llm_or_policy_available"
                    self._emit(emit_cb, "execution.stopped", {"agent_name": agent_name, "stop_reason": state.stop_reason})
                    break

                self._emit(
                    emit_cb,
                    "agent.decision_recorded",
                    {
                        "agent_name": agent_name,
                        "iteration": len(state.steps) + 1,
                        "status": "final" if (decision.final is not None or decision.action is None) else "action_selected",
                        "decision_summary": decision.thought,
                        "action": decision.action,
                        "arguments": decision.arguments,
                    },
                )

                if decision.final is not None or decision.action is None:
                    state.stop_reason = "final_answer"
                    state.artifacts["final"] = decision.final or {}
                    state.steps.append(
                        ReActStep(
                            index=len(state.steps) + 1,
                            thought=decision.thought,
                            status="final",
                            observation="Final structured result produced.",
                        )
                    )
                    break

                self._emit(
                    emit_cb,
                    "tool.execution_started",
                    {
                        "agent_name": agent_name,
                        "tool_name": decision.action,
                        "arguments": decision.arguments,
                        "iteration": state.iterations + 1,
                    },
                )
                result = await self.executor.execute(decision.action, decision.arguments, state)
                step = self.observations.record(state, decision, result)
                self._emit(
                    emit_cb,
                    "tool.execution_completed" if result.ok else "tool.execution_failed",
                    {
                        "agent_name": agent_name,
                        "tool_name": decision.action,
                        "arguments": decision.arguments,
                        "ok": result.ok,
                        "latency_ms": round(result.latency_ms, 1),
                        "observation_summary": step.observation,
                        "error": result.error,
                        "iteration": state.iterations,
                    },
                )

            self._emit(
                emit_cb,
                "agent.completed",
                {
                    "agent_name": agent_name,
                    "stop_reason": state.stop_reason,
                    "iterations": state.iterations,
                    "steps_recorded": len(state.steps),
                },
            )
            return state
        except ExecutionCancelledError:
            self._emit(
                emit_cb,
                "agent.failed",
                {"agent_name": agent_name, "stop_reason": "cancelled_by_user", "error": "Cancelled by user"},
            )
            raise
        except Exception as exc:
            self._emit(
                emit_cb,
                "agent.failed",
                {"agent_name": agent_name, "error": f"{type(exc).__name__}: {exc}"},
            )
            raise
