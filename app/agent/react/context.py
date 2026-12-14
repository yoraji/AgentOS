import json

from app.agent.react.registry import ToolRegistry
from app.agent.react.state import ReActState

REACT_SYSTEM_TEMPLATE = """You are the reasoning core of the {agent_name} in an AI TikTok content platform.
You operate in a strict ReAct loop: Thought -> Action -> Observation, repeating until you can return a verified Final result.

Security and operating rules:
- You may ONLY call tools listed in the Tool Registry below. Never request shell, Python eval, or unregistered tools.
- Call at most ONE tool per turn with arguments matching its JSON schema.
- Read every Observation carefully. If a tool fails, adapt your next query or arguments instead of repeating the exact same call.
- Every factual claim in your final result must be backed by evidence retrieved through tools, with its source URL.
- For recent AI preprints, use search_arxiv -> fetch_paper -> extract_claims -> assess_relevance. For psychology, habits, neuroscience, or general science topics, use search_references -> fetch_reference -> extract_reference_claims -> assess_relevance.
- Stop as soon as you have enough verified evidence; do not waste iterations.

Available tools:
{tools_json}

Return ONLY valid JSON in one of these two forms:
1) To call a tool:
{{"thought": "why you are calling this tool now", "action": "tool_name", "arguments": {{...}}}}
2) To finish:
{{"thought": "why the task is complete", "final": {{...structured result...}}}}"""


class ContextBuilder:
    def __init__(self, registry: ToolRegistry, system_template: str | None = None) -> None:
        self.registry = registry
        self.system_template = system_template or REACT_SYSTEM_TEMPLATE

    def system_prompt(self, agent_name: str) -> str:
        tools_json = json.dumps(self.registry.describe(), indent=2)
        return self.system_template.format(agent_name=agent_name, tools_json=tools_json)

    def user_prompt(self, state: ReActState) -> str:
        return (
            f"Task: {state.task}\n\n"
            f"Execution history ({state.iterations} tool calls so far):\n{state.history_text()}\n\n"
            "Decide the next single action, or return the final structured result if the task is complete."
        )
