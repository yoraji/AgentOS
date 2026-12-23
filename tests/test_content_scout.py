"""ContentScout (Phase 2): a ReAct agent that proposes reel angles; its tools enforce the rules, not the model.

No network and no real model: discovery and the evidence check are patched, and model decisions are scripted.
"""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.agent import content_scout
from app.agent.content_scout import ContentScout, hook_words, known_numbers
from app.agent.llm import LLMClient, LLMFailureError, ProviderError
from app.agent.react.state import ReActDecision, ReActState
from app.agent.topic_signals import EvidenceProbe
from app.config import Settings
from app.schemas import ContentPillar, TopicCandidate, TrendSignal

AI = ContentPillar.AI_TECHNOLOGY_FUTURE
WIKI = TrendSignal(keyword="Signs of AI writing", source="wikipedia_pageviews", metric="growth_pct_7d", value=317.0,
                   captured_at="2026-12-23T00:00:00+00:00", url="https://en.wikipedia.org/wiki/Signs_of_AI_writing")


def candidates() -> list[TopicCandidate]:
    return [
        TopicCandidate(topic="Signs of AI writing", pillar=AI, source_kind="trend_signal", source_urls=[WIKI.url],
                       evidence_hint="Trend signal from wikipedia_pageviews (growth_pct_7d=317.0)", trend_signal=WIKI,
                       evidence_depth=1200),
        TopicCandidate(topic="An Introduction to Life-Cycle Emissions of Artificial Intelligence Hardware", pillar=AI,
                       source_kind="scholarly_openalex", source_urls=["https://doi.org/10.1109/example"],
                       evidence_hint="IEEE Micro (2023), cited 41 times.", evidence_depth=9542),
    ]


def scout(tmp_path: Path, **extra) -> ContentScout:
    base = dict(output_dir=tmp_path, allow_offline_fallback=True, openai_api_key=None, discovery_live_signals=True)
    s = ContentScout(Settings(**{**base, **extra}))
    s.discovery.discover = AsyncMock(return_value=candidates())
    return s


def run(s: ContentScout, depth: int | None = 300):
    probe = None if depth is None else EvidenceProbe(depth, ["Do teachers spot AI? (2024, cited 327)"] if depth else [])
    with patch.object(content_scout, "evidence_probe", AsyncMock(return_value=probe)):
        return asyncio.run(s.scout())


def model(tmp_path: Path) -> ContentScout:
    """A Scout whose decisions come from a (scripted) model, with offline fallback off as in production."""
    return scout(tmp_path, llm_provider="gemini", gemini_api_key="g-key", allow_offline_fallback=False)


def decide(action: str | None = None, final: dict | None = None, **arguments) -> ReActDecision:
    return ReActDecision(thought="scripted", action=action, arguments=arguments, final=final)


def propose(cid: str, angle: str, hook: str, reason: str = "", research_query: str = "AI text detection") -> ReActDecision:
    return decide("propose_angle", candidate_id=cid, angle=angle, hook=hook, reason=reason, research_query=research_query)


# --------------------------------------------------------------------------- without a model
def test_offline_policy_gathers_and_proposes_sourced_angles(tmp_path):
    result = run(scout(tmp_path))
    assert result.decision_mode == "offline_policy" and result.status == "awaiting_human_choice"
    assert [p.based_on for p in result.picks] == [c.topic for c in candidates()]
    assert result.picks[0].source_urls == [WIKI.url] and result.picks[0].trend_signal == WIKI
    assert all(5 <= hook_words(p.hook) <= 12 for p in result.picks)
    assert all(p.evidence_depth == 300 for p in result.picks)


def test_no_model_and_no_fallback_stops_with_an_error(tmp_path):
    with pytest.raises(LLMFailureError, match="No LLM provider"):
        run(scout(tmp_path, llm_provider="gemini", gemini_api_key=None, allow_offline_fallback=False))


# --------------------------------------------------------------------------- the model path and the tool rules
def test_tools_refuse_bad_proposals_and_sources_never_come_from_the_model(tmp_path):
    (tmp_path / "20261212-022607-pipeline-what-is-an-ai-context-window").mkdir()
    s = model(tmp_path)
    script = [
        decide("gather_candidates", limit=8),
        propose("T1", "How to spot text written by AI", "Spot AI text"),  # 3-word hook.
        propose("T1", "How to spot text written by AI", "This is how you spot AI writing",
                reason="Searches rose 500% this week"),  # 500 is not in the data.
        propose("T1", "How to spot text written by AI", "This is how you spot AI writing",
                reason="Wikipedia reading of Signs of AI writing rose 317% in a week"),
        propose("T2", "What is an AI context window", "Your chatbot forgets more than you think"),  # Produced before.
        propose("T9", "Anything at all here", "A hook with enough words in it"),  # Unknown candidate.
        decide(final={"picks": ["P1"]}),  # Rejected: only one angle while T2 is untried.
        propose("T2", "The hidden carbon cost of AI chips", "Every AI answer starts with a chip somewhere"),
        decide(final={"picks": ["P2", "P1"], "source_urls": ["https://made-up.example"]}),
    ]
    with patch.object(LLMClient, "complete_json", AsyncMock(side_effect=script)):
        result = run(s)
    assert result.decision_mode == "llm" and result.stop_reason == "final_answer"
    assert [p.angle for p in result.picks] == ["The hidden carbon cost of AI chips", "How to spot text written by AI"]
    assert result.picks[0].source_urls == ["https://doi.org/10.1109/example"]
    assert result.picks[1].source_urls == [WIKI.url] and "317" in result.picks[1].reason
    assert "made-up" not in json.dumps(result.model_dump())


def test_each_refusal_says_why(tmp_path):
    (tmp_path / "20261212-022607-pipeline-what-is-an-ai-context-window").mkdir()
    s = model(tmp_path)
    errors: list[str] = []
    original = s.engine.observations.record

    def record(state, decision, result):
        if not result.ok:
            errors.append(result.error)
        return original(state, decision, result)

    s.engine.observations.record = record
    script = [
        decide("gather_candidates", limit=8),
        propose("T1", "How to spot text written by AI", "Spot AI text"),
        propose("T1", "How to spot text written by AI", "This is how you spot AI writing", reason="Up 500%"),
        propose("T2", "What is an AI context window", "Your chatbot forgets more than you think"),
        propose("T9", "Anything at all here", "A hook with enough words in it"),
        decide(final={"picks": []}),
        decide(final={"picks": []}),
        decide(final={"picks": []}),
    ]
    with patch.object(LLMClient, "complete_json", AsyncMock(side_effect=script)):
        result = run(s)  # The model insists on finishing with nothing: an empty shortlist, explained.
    assert "3 words" in errors[0] and "500" in errors[1] and "already produced" in errors[2] and "Unknown" in errors[3]
    assert result.picks == [] and result.notes


def test_an_angle_without_cited_research_is_refused(tmp_path):
    s = model(tmp_path)
    script = [decide("gather_candidates", limit=8),
              propose("T1", "How to spot text written by AI", "This is how you spot AI writing"),
              decide(final={"picks": []}), decide(final={"picks": []}), decide(final={"picks": []})]
    with patch.object(LLMClient, "complete_json", AsyncMock(side_effect=script)):
        result = run(s, depth=0)
    assert result.picks == []


def test_a_provider_failure_keeps_accepted_angles(tmp_path):
    s = model(tmp_path)
    failure = ProviderError("server", "gemini", "gemini-3.5-flash-lite", "overloaded", 503)
    script = [decide("gather_candidates", limit=8),
              propose("T1", "How to spot text written by AI", "This is how you spot AI writing"),
              failure]
    with patch.object(LLMClient, "complete_json", AsyncMock(side_effect=script)):
        result = run(s)
    assert result.stop_reason == "provider_failure" and len(result.picks) == 1
    assert any("provider failed" in n for n in result.notes)


def test_a_provider_failure_before_any_angle_is_an_error(tmp_path):
    failure = ProviderError("location_unsupported", "gemini", "gemini-3.5-flash-lite", "User location is not supported", 400)
    with patch.object(LLMClient, "complete_json", AsyncMock(side_effect=[failure])):
        with pytest.raises(LLMFailureError, match="ContentScout"):
            run(model(tmp_path))


# --------------------------------------------------------------------------- helpers
def test_known_numbers_are_the_tool_figures_only():
    trend, paper = candidates()
    assert {"317", "1200"} <= known_numbers(trend) and "500" not in known_numbers(trend)
    assert {"2023", "41", "9542"} <= known_numbers(paper)


def test_hook_words_count_words_not_punctuation():
    assert hook_words("Your chatbot forgets more than you think…") == 7
    assert hook_words("AI isn't magic — it's math.") == 5


# --------------------------------------------------------------------------- the agent's environment
def test_the_agent_sees_the_whole_shortlist_with_findings_and_keywords(tmp_path):
    s = scout(tmp_path)
    assert s.engine.observations.max_observation_chars >= 8000  # 1,800 cut a live shortlist to 7 of 12.
    big = [TopicCandidate(topic=f"Candidate number {i} about AI chips", pillar=AI, source_kind="scholarly_openalex",
                          source_urls=[f"https://doi.org/10.1/{i}"], research_query="AI chip energy",
                          evidence_hint=f"Nature (2025), cited {i} times. Finding: " + "x" * 200, evidence_depth=40 + i,
                          evidence_examples=[f"Work {i} (2024, cited 9)"]) for i in range(12)]
    s.discovery.discover = AsyncMock(return_value=big)
    state = ReActState(task="t", agent_name="ContentScout")
    result = asyncio.run(s.engine.executor.execute("gather_candidates", {"limit": 12}, state))
    step = s.engine.observations.record(state, decide("gather_candidates", limit=12), result)
    assert "T12 |" in step.observation and "truncated" not in step.observation
    assert "research keywords: 'AI chip energy' -> evidence: 51 cited works" in step.observation
    assert "e.g. Work 11 (2024, cited 9)" in step.observation and "Finding:" in step.observation


def test_working_memory_keeps_every_candidate_and_accepted_angle_in_view(tmp_path):
    s = scout(tmp_path)
    state = ReActState(task="t", agent_name="ContentScout")
    with patch.object(content_scout, "evidence_probe", AsyncMock(return_value=EvidenceProbe(12))):
        asyncio.run(s.engine.executor.execute("gather_candidates", {"limit": 8}, state))
        asyncio.run(s.engine.executor.execute("propose_angle", {
            "candidate_id": "T1", "angle": "How to spot text written by AI", "hook": "This is how you spot AI writing",
            "research_query": "AI text detection"}, state))
    prompt = s.engine.context.user_prompt(state)
    assert "WORKING MEMORY" in prompt and "T2: An Introduction to Life-Cycle" in prompt
    assert "T1: Signs of AI writing (trend_signal, growth_pct_7d=317, evidence 1200) [has an accepted angle]" in prompt
    assert "P1: How to spot text written by AI | hook: This is how you spot AI writing" in prompt


def test_everyday_keywords_with_no_research_are_refused_with_a_hint(tmp_path):
    s = scout(tmp_path)
    state = ReActState(task="t", agent_name="ContentScout")
    asyncio.run(s.engine.executor.execute("gather_candidates", {"limit": 8}, state))
    with patch.object(content_scout, "evidence_probe", AsyncMock(return_value=EvidenceProbe(0))):
        refused = asyncio.run(s.engine.executor.execute("propose_angle", {
            "candidate_id": "T1", "angle": "Why AI chatbots flatter you", "hook": "Your chatbot agrees with you too much",
            "research_query": "chatbots flatter"}, state))
    assert not refused.ok and "technical term" in refused.error and "chatbots flatter" in refused.error
    with patch.object(content_scout, "evidence_probe", AsyncMock(return_value=EvidenceProbe(85, ["Sycophancy in LLMs (2024, cited 60)"]))):
        accepted = asyncio.run(s.engine.executor.execute("propose_angle", {
            "candidate_id": "T1", "angle": "Why AI chatbots flatter you", "hook": "Your chatbot agrees with you too much",
            "research_query": "LLM sycophancy"}, state))
    assert accepted.ok
    pick = state.artifacts["proposals"]["P1"]
    assert pick.research_query == "LLM sycophancy" and pick.evidence_depth == 85
    assert pick.evidence_examples == ["Sycophancy in LLMs (2024, cited 60)"]


def test_arxiv_search_keeps_only_on_topic_recent_preprints_and_is_paced(tmp_path):
    from app.agent import topic_signals

    s = scout(tmp_path)
    state = ReActState(task="t", agent_name="ContentScout")
    calls: list[tuple] = []

    async def fake_arxiv(search_query, id_list, max_results, sort_by="submittedDate"):
        calls.append((search_query, max_results, sort_by))
        return [
            {"title": "Detecting Hallucinations on the Fly", "url": "https://arxiv.org/abs/2612.1",
             "published": "2026-12-21", "abstract": "We detect LLM hallucinations with probes. More."},
            {"title": "Dovetail: Sound Assume-Guarantee Proofs for Out-of-Order Cores", "url": "https://arxiv.org/abs/2612.2",
             "published": "2026-12-22", "abstract": "Model checking does not scale to large cores."},
            {"title": "Older hallucination detection study", "url": "https://arxiv.org/abs/2401.3",
             "published": "2024-01-06", "abstract": "Large language model hallucination detection benchmark."},
        ]

    pace = AsyncMock()
    with patch("app.agent.research_agent._query_arxiv", side_effect=fake_arxiv), patch.object(topic_signals, "pace", pace):
        result = asyncio.run(s.engine.executor.execute(
            "search_fresh_research", {"query": "LLM hallucination detection", "source": "arxiv"}, state))
    query, _, sort_by = calls[0]
    assert query.startswith("abs:llm AND abs:hallucination AND abs:detection AND submittedDate:[")
    assert sort_by == "relevance" and pace.await_args.args == ("arxiv", 3.0)
    summary = result.data["summary"]
    assert "Dovetail" not in summary  # Off topic: dropped even though arXiv returned it.
    assert summary.index("Detecting Hallucinations") < summary.index("Older hallucination")  # Newest first.
    assert "Finding: We detect LLM hallucinations with probes." in summary
