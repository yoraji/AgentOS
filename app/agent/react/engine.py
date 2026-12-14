from typing import Protocol

from pydantic import ValidationError

from app.agent.llm import LLMClient
from app.agent.react.context import ContextBuilder
from app.agent.react.executor import ToolExecutor
from app.agent.react.observation import ObservationHandler
from app.agent.react.registry import ToolRegistry
from app.agent.react.state import ReActDecision, ReActState, ReActStep
from app.agent.react.stop import StopController
from app.config import Settings, get_settings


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
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)
        self.registry = registry
        self.executor = ToolExecutor(registry)
        self.observations = ObservationHandler()
        self.context = ContextBuilder(registry, system_template=system_template)
        self.policy = policy
        self.max_iterations = max_iterations

    async def run(
        self,
        agent_name: str,
        task: str,
        initial_artifacts: dict | None = None,
    ) -> ReActState:
        state = ReActState(task=task, agent_name=agent_name, artifacts=initial_artifacts or {})
        stop = StopController(max_iterations=self.max_iterations)
        llm_failures = 0

        while True:
            stop_reason = stop.check(state)
            if stop_reason:
                state.stop_reason = stop_reason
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
                    llm_failures += 1
                    state.steps.append(
                        ReActStep(
                            index=len(state.steps) + 1,
                            thought="The LLM returned an invalid decision format.",
                            status="error",
                            observation=f"Decision parse error: {exc}",
                        )
                    )
                    continue
            elif self.policy is not None:
                decision = self.policy.decide(state)
            else:
                state.stop_reason = "no_llm_or_policy_available"
                break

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

            result = await self.executor.execute(decision.action, decision.arguments, state)
            self.observations.record(state, decision, result)

        return state
