"""Phase 1 of the Content Scout: AI/technology focus, real curiosity signals, evidence depth, no repeats.

Nothing here touches the network: Wikipedia and OpenAlex calls are patched.
"""

import asyncio
import json
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.agent import topic_signals
from app.agent.topic_discovery import TopicDiscovery
from app.agent.topic_signals import EvidenceProbe, PastTopics, pageview_growth, search_terms, wikipedia_curiosity
from app.config import Settings
from app.schemas import ContentPillar, TopicCandidate, TrendSignal

AI = ContentPillar.AI_TECHNOLOGY_FUTURE


def discovery(tmp_path: Path, **extra) -> TopicDiscovery:
    base = dict(openai_api_key=None, output_dir=tmp_path, content_focus="ai_technology_future",
                discovery_live_signals=True)
    return TopicDiscovery(Settings(**{**base, **extra}))


def run(disc: TopicDiscovery, wiki=(), depths: dict[str, int | None] | None = None, default_depth=500, **kwargs):
    """``depths`` maps a research query to its evidence count (None = the probe failed)."""
    probed: list[str] = []

    async def fake_depth(research_query: str) -> EvidenceProbe | None:
        probed.append(research_query)
        depth = (depths or {}).get(research_query, default_depth)
        return None if depth is None else EvidenceProbe(depth, [f"Example work on {research_query} (2024, cited 50)"])

    async def fake_wiki() -> list[TrendSignal]:
        return list(wiki)

    with patch.object(disc, "_live_openalex", return_value=[]), patch.object(disc, "_live_arxiv", return_value=[]), \
            patch.object(disc, "_wikipedia_signals", side_effect=fake_wiki), \
            patch.object(disc, "_evidence_probe", side_effect=fake_depth):
        return asyncio.run(disc.discover(limit=10, include_live=True, **kwargs))


def write_run(output: Path, name: str, topic: str | None) -> None:
    folder = output / name
    folder.mkdir(parents=True)
    if topic:
        (folder / "orchestrator_result.json").write_text(json.dumps({"script": {"topic": topic}}), encoding="utf-8")


# --------------------------------------------------------------------------- focus
def test_discovery_searches_ai_and_technology_by_default(tmp_path):
    assert Settings.model_fields["content_focus"].default == "ai_technology_future"
    candidates = run(discovery(tmp_path))
    assert candidates and {c.pillar for c in candidates} == {AI}


def test_an_explicit_pillar_or_all_still_works(tmp_path):
    assert {c.pillar for c in run(discovery(tmp_path), pillar=ContentPillar.SCIENCE_DISCOVERIES)} == {
        ContentPillar.SCIENCE_DISCOVERIES}
    assert {c.pillar for c in run(discovery(tmp_path, content_focus="all"))} == set(ContentPillar)
    with pytest.raises(ValueError, match="CONTENT_FOCUS"):
        run(discovery(tmp_path, content_focus="cooking"))


# --------------------------------------------------------------------------- curiosity signals
def test_rising_wikipedia_reading_becomes_a_sourced_candidate(tmp_path):
    signal = TrendSignal(keyword="Vibe coding", source="wikipedia_pageviews", metric="growth_pct_7d", value=85.0,
                         captured_at="2026-12-23T00:00:00+00:00", url="https://en.wikipedia.org/wiki/Vibe_coding")
    candidates = run(discovery(tmp_path), wiki=[signal])
    found = [c for c in candidates if c.topic == "Vibe coding"]
    assert found and found[0].trend_signal == signal and found[0].source_urls == [signal.url]
    assert found[0].requires_research and found[0].assessment.trend_relevance is not None


def test_pageview_growth_compares_the_last_week_with_the_four_before():
    assert pageview_growth([100] * 28 + [200] * 7) == (200.0, 100.0)
    assert pageview_growth([100] * 5) is None  # Too little data.
    assert pageview_growth([0] * 28 + [50] * 7) is None  # No baseline: no honest growth figure.


def test_wikipedia_signals_keep_only_real_rises_with_enough_readers():
    daily = {
        "Vibe_coding": [1000] * 28 + [3000] * 7,  # +200%: kept.
        "ChatGPT": [50000] * 35,  # Flat: dropped.
        "Diffusion_model": [100] * 28 + [400] * 7,  # Rising but too few readers: dropped.
        "Claude_(language_model)": [2000] * 28 + [2600] * 7,  # +30%, from the day's top list: kept.
    }

    async def fake_daily(client, article, end, headers):
        assert end == date(2026, 12, 22)  # Data lags a day.
        if article == "Quantum_computing":
            raise RuntimeError("boom")  # One failing article never stops the others.
        return daily.get(article, [])

    async def fake_top(client, day, headers):
        return ["Claude_(language_model)"]

    with patch.object(topic_signals, "_article_daily", side_effect=fake_daily), \
            patch.object(topic_signals, "_top_ai_titles", side_effect=fake_top), \
            patch.object(topic_signals, "WIKIMEDIA_PAUSE_SECONDS", 0):
        signals = asyncio.run(wikipedia_curiosity(today=date(2026, 12, 23)))
    assert [(s.keyword, s.value) for s in signals] == [("Vibe coding", 200.0), ("Claude (language model)", 30.0)]
    assert signals[0].url == "https://en.wikipedia.org/wiki/Vibe_coding" and signals[0].source == "wikipedia_pageviews"


def test_a_rate_limit_stops_asking_and_keeps_what_was_found():
    calls = []

    async def fake_daily(client, article, end, headers):
        calls.append(article)
        if len(calls) == 1:
            return [1000] * 28 + [3000] * 7
        raise topic_signals.RateLimitedError(article)

    async def no_top(client, day, headers):
        return []

    with patch.object(topic_signals, "_article_daily", side_effect=fake_daily), \
            patch.object(topic_signals, "_top_ai_titles", side_effect=no_top), \
            patch.object(topic_signals, "WIKIMEDIA_PAUSE_SECONDS", 0):
        signals = asyncio.run(wikipedia_curiosity(today=date(2026, 12, 23)))
    assert len(calls) == 2 and [s.keyword for s in signals] == [topic_signals._title(topic_signals.AI_TECH_WATCHLIST[0])]


def test_the_top_list_filter_finds_ai_titles_only():
    titles = ["Taylor_Swift", "OpenAI", "Quantum_computing", "Christmas", "Artificial_intelligence", "Aida",
              "Wikipedia:Signs_of_AI_writing", "Special:Search"]
    response = httpx.Response(200, json={"items": [{"articles": [{"article": t} for t in titles]}]})

    async def fake_get(client, url, **kwargs):
        return response.__class__(200, json=response.json(), request=httpx.Request("GET", url))

    with patch.object(topic_signals, "get_with_retry", side_effect=fake_get):
        found = asyncio.run(topic_signals._top_ai_titles(None, date(2026, 12, 22), {}))
    assert found == ["OpenAI", "Quantum_computing", "Artificial_intelligence"]


# --------------------------------------------------------------------------- evidence depth
def test_topics_without_citable_evidence_are_dropped_and_unknown_depth_is_kept(tmp_path):
    # Probes search each topic's research keywords (the curated scholarly query), never the display wording.
    depths = {"lost in the middle long context language models": 0,
              "retrieval augmented generation knowledge intensive": None}
    candidates = run(discovery(tmp_path), depths=depths)
    topics = {c.topic: c.evidence_depth for c in candidates}
    assert "Why AI models forget earlier instructions" not in topics
    assert topics["How RAG helps AI answer from your own documents"] is None  # Probe failed: never read as zero.
    assert topics["Can AI agents really reason across multiple images?"] == 500


def test_deeper_evidence_ranks_higher_when_all_else_is_equal(tmp_path):
    base = run(discovery(tmp_path, discovery_live_signals=False))[0]
    thin = base.model_copy(update={"topic": "thin", "evidence_depth": 3})
    deep = base.model_copy(update={"topic": "deep", "evidence_depth": 20000})
    unknown = base.model_copy(update={"topic": "unknown", "evidence_depth": None})
    ranked = TopicDiscovery._rank([unknown, thin, deep], {}, {})
    assert [c.topic for c in ranked] == ["deep", "thin", "unknown"]


def test_live_signals_off_makes_no_probe(tmp_path):
    disc = discovery(tmp_path, discovery_live_signals=False)
    with patch.object(disc, "_live_openalex", return_value=[]), patch.object(disc, "_live_arxiv", return_value=[]), \
            patch.object(disc, "_wikipedia_signals") as wiki, patch.object(disc, "_evidence_probe") as depth:
        candidates = asyncio.run(disc.discover(limit=5, include_live=True))
    assert candidates and not wiki.called and not depth.called and all(c.evidence_depth is None for c in candidates)


def test_search_terms_drop_filler_words():
    assert search_terms("Why do AI models really forget earlier instructions?") == "ai models forget earlier instructions"


# --------------------------------------------------------------------------- repeats
def test_topics_already_produced_are_left_out(tmp_path):
    write_run(tmp_path, "20261212-022607-pipeline-how-rag-helps-ai", "How RAG helps AI answer from your own documents")
    topics = [c.topic for c in run(discovery(tmp_path))]
    assert "How RAG helps AI answer from your own documents" not in topics
    assert "Why AI models forget earlier instructions" in topics
    allowed = [c.topic for c in run(discovery(tmp_path, discovery_allow_repeats=True))]
    assert "How RAG helps AI answer from your own documents" in allowed


def test_past_topics_match_rewordings_and_cut_folder_names(tmp_path):
    write_run(tmp_path, "20261212-021806-what-is-an-ai-context-window", None)  # Only the folder name.
    write_run(tmp_path, "20261219-161223-pipeline-why-large-language-models-hallucin", None)  # Cut at 34 characters.
    (tmp_path / "reel_assets").mkdir()  # Not a run folder.
    past = PastTopics(tmp_path)
    assert past.covered_by("What is an AI context window?") == "20261212-021806-what-is-an-ai-context-window"
    assert past.covered_by("Why large language models hallucinate and guess") == (
        "20261219-161223-pipeline-why-large-language-models-hallucin")
    assert past.covered_by("How GPUs made deep learning possible") is None
    assert len(past.entries) == 2


# --------------------------------------------------------------------------- search environment (live-run fixes)
def openalex_reply(payload: dict, requests: list):
    async def fake_get(client, url, **kwargs):
        requests.append({"url": url, **kwargs})
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))
    return fake_get


def test_evidence_probe_matches_title_and_abstract_sends_the_key_and_caches(tmp_path):
    requests: list = []
    payload = {"meta": {"count": 12}, "results": [
        {"display_name": "Do teachers spot AI?", "publication_year": 2024, "cited_by_count": 327}]}
    cache = topic_signals.SignalCache(tmp_path, 24)
    with patch.object(topic_signals, "get_with_retry", side_effect=openalex_reply(payload, requests)), \
            patch.object(topic_signals, "pace", AsyncMock()), \
            patch("app.config.get_settings", return_value=Settings(openalex_api_key="oa-key")):
        probe = asyncio.run(topic_signals.evidence_probe("How to spot AI-written text, really?", cache=cache))
        again = asyncio.run(topic_signals.evidence_probe("How to spot AI-written text, really?", cache=cache))
    assert probe == again == EvidenceProbe(12, ["Do teachers spot AI? (2024, cited 327)"])
    assert len(requests) == 1  # The second answer came from the cache.
    flt = requests[0]["params"]["filter"]
    assert flt.startswith("title_and_abstract.search:spot ai written text,") and "cited_by_count:>9" in flt
    assert requests[0]["headers"]["Authorization"] == "Bearer oa-key"


def test_a_failed_probe_is_unknown_not_zero(tmp_path):
    async def boom(client, url, **kwargs):
        raise httpx.ConnectError("down")
    with patch.object(topic_signals, "get_with_retry", side_effect=boom), patch.object(topic_signals, "pace", AsyncMock()):
        assert asyncio.run(topic_signals.evidence_probe("LLM sycophancy")) is None


def test_recent_works_are_filtered_by_date_and_keep_their_abstracts():
    from tests.test_topic_discovery import OPENALEX_WORK

    requests: list = []
    with patch.object(topic_signals, "get_with_retry", side_effect=openalex_reply({"results": [OPENALEX_WORK]}, requests)), \
            patch.object(topic_signals, "pace", AsyncMock()):
        works = asyncio.run(topic_signals.search_recent_works("AI chip energy", today=date(2026, 12, 23)))
    assert "from_publication_date:2023-01-01" in requests[0]["params"]["filter"]
    assert "title_and_abstract.search:ai chip energy" in requests[0]["params"]["filter"]
    assert works[0]["title"].startswith("The nature of procrastination") and works[0]["abstract"]


def test_wikipedia_answers_are_cached_for_the_day(tmp_path):
    calls: list[str] = []

    async def fake_daily(client, article, end, headers):
        calls.append(article)
        return [1000] * 28 + [3000] * 7

    async def no_top(client, day, headers):
        return []

    cache = topic_signals.SignalCache(tmp_path, 24)
    with patch.object(topic_signals, "_article_daily", side_effect=fake_daily), \
            patch.object(topic_signals, "_top_ai_titles", side_effect=no_top), \
            patch.object(topic_signals, "WIKIMEDIA_PAUSE_SECONDS", 0):
        first = asyncio.run(wikipedia_curiosity(today=date(2026, 12, 23), cache=cache))
        count = len(calls)
        second = asyncio.run(wikipedia_curiosity(today=date(2026, 12, 23), cache=cache))
    assert count == len(topic_signals.AI_TECH_WATCHLIST) and len(calls) == count  # No request the second time.
    assert [s.keyword for s in first] == [s.keyword for s in second]


def test_the_wikimedia_contact_is_used_only_when_set():
    assert topic_signals.wikimedia_headers()["User-Agent"].endswith("(educational content research)")
    assert "me@example.org" in topic_signals.wikimedia_headers("me@example.org")["User-Agent"]


def test_each_candidate_probes_its_research_keywords_and_papers_are_not_dropped(tmp_path):
    paper = TopicCandidate(topic="An analog-AI chip for energy-efficient speech recognition", pillar=AI,
                           source_kind="scholarly_openalex", source_urls=["https://doi.org/10.1038/x"])
    signal = TrendSignal(keyword="AI alignment", source="wikipedia_pageviews", metric="growth_pct_7d", value=27.0,
                         captured_at="2026-12-23T00:00:00+00:00", url="https://en.wikipedia.org/wiki/AI_alignment")
    disc = discovery(tmp_path)
    probed: list[str] = []

    async def fake_probe(research_query):
        probed.append(research_query)
        return EvidenceProbe(0)  # Everything with keywords "has no evidence" here.

    with patch.object(disc, "_live_openalex", return_value=[paper]), patch.object(disc, "_live_arxiv", return_value=[]), \
            patch.object(disc, "_wikipedia_signals", AsyncMock(return_value=[signal])), \
            patch.object(disc, "_evidence_probe", side_effect=fake_probe):
        candidates = asyncio.run(disc.discover(limit=10, include_live=True))
    assert "AI alignment" in probed and "multimodal agents reasoning benchmark" in probed
    assert paper.topic not in probed and all(q for q in probed)
    assert [c.topic for c in candidates] == [paper.topic]  # Only the paper (no keywords to probe) is kept.


def test_abstract_snippet_is_the_first_sentence_within_the_limit():
    assert topic_signals.abstract_snippet("AI chips use energy. More text.") == "AI chips use energy."
    long = "word " * 80
    assert topic_signals.abstract_snippet(long).endswith("…") and len(topic_signals.abstract_snippet(long)) <= 220
    assert topic_signals.abstract_snippet("") == "(no abstract)"


def test_keyword_check_allows_word_endings_and_the_llm_alias():
    assert topic_signals.mentions("detection", "we keep detecting errors")
    assert topic_signals.mentions("sycophancy", "a sycophantic model")
    assert topic_signals.mentions("llm", "a large language model answers")
    assert not topic_signals.mentions("hallucination", "model checking for out-of-order cores")


def test_recent_preprints_ask_for_the_last_three_years_and_are_cached(tmp_path):
    calls: list[str] = []

    async def fake_arxiv(search_query, id_list, max_results, sort_by="submittedDate"):
        calls.append(search_query)
        return [{"title": "LLM sycophancy probes", "url": "u", "published": "2026-01-01", "abstract": "sycophancy"}]

    cache = topic_signals.SignalCache(tmp_path, 24)
    with patch("app.agent.research_agent._query_arxiv", side_effect=fake_arxiv), patch.object(topic_signals, "pace", AsyncMock()):
        first = asyncio.run(topic_signals.search_recent_preprints("LLM sycophancy", cache=cache, today=date(2026, 12, 23)))
        second = asyncio.run(topic_signals.search_recent_preprints("LLM sycophancy", cache=cache, today=date(2026, 12, 23)))
    assert calls == ["abs:llm AND abs:sycophancy AND submittedDate:[202301010000 TO 202612232359]"]
    assert first == second and len(first) == 1


def test_todays_top_titles_are_measured_before_the_watchlist():
    calls: list[str] = []

    async def fake_daily(client, article, end, headers):
        calls.append(article)
        if len(calls) > 1:
            raise topic_signals.RateLimitedError(article)
        return [1000] * 28 + [4000] * 7

    async def top(client, day, headers):
        return ["Signs_of_AI_writing"]

    with patch.object(topic_signals, "_article_daily", side_effect=fake_daily), \
            patch.object(topic_signals, "_top_ai_titles", side_effect=top), \
            patch.object(topic_signals, "WIKIMEDIA_PAUSE_SECONDS", 0):
        signals = asyncio.run(wikipedia_curiosity(today=date(2026, 12, 23)))
    assert calls[0] == "Signs_of_AI_writing" and [s.keyword for s in signals] == ["Signs of AI writing"]
