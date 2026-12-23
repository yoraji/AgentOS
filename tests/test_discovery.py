"""Multi-source discovery. Every HTTP response and model decision here is mocked; nothing touches the network."""

import asyncio
import functools
import json
import re
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.agent.discovery import sources as src
from app.agent.discovery.analysis import assess, independent_groups, is_same_work, merge_works, possible_conflict, same_author
from app.agent.discovery.judge import FocusVerdict, EvidenceReview, ScreenResponse
from app.agent.discovery.models import DiscoveredItem, ResearchQuestion, SearchSpec, SourceAssessment, SourceKind
from app.agent.discovery.planning import QueryPlanner, is_redundant, topic_pillar
from app.agent.discovery.session import MAX_SEARCHES, DiscoverySession, DiscoveryToolkit
from app.agent.discovery.sources import (
    DiscoveryExecutor,
    DiscoverySource,
    SearchCache,
    SourceRegistry,
    default_registry,
    normalize_arxiv_id,
    normalize_doi,
)
from app.agent.evidence_graph import EvidenceGraph, evidence_confidence
from app.agent.llm import LLMFailureError
from app.agent.react.state import ReActDecision, ReActState, ReActStep
from app.agent.research_agent import ResearchAgent
from app.config import Settings
from app.schemas import EvidenceNodeType, EvidenceRelation

TASK = "Does caffeine improve reaction time?"


# --------------------------------------------------------------------------- helpers
def mock_http(handler):
    """Every httpx.AsyncClient created inside the block talks to ``handler``; retry pauses take no time."""
    client = functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    return patch.multiple("app.agent.reference_sources.httpx", AsyncClient=client)


def item(ref="doi:10.1/a", title="Caffeine and reaction time in adults", **kw) -> DiscoveredItem:
    base = dict(
        reference_id=ref, provider="crossref", kind=SourceKind.PEER_REVIEWED, url=f"https://example.org/{ref}", title=title,
        abstract="Sixty adults took part in this randomized study. We found that caffeine improved reaction time more than placebo.",
        published="2020-01-01", authors=[f"Ann {ref[-1].upper()}uthor"], source_ids={"crossref": ref},
    )
    return DiscoveredItem(**{**base, **kw})


def registry(**searches) -> SourceRegistry:
    reg = SourceRegistry()
    for name, fn in searches.items():
        reg.register(DiscoverySource(name, name, fn, ("evidence",), min_interval_seconds=0.0))
    return reg


def returns(*items):
    async def search(query, limit):
        return list(items)
    return search


def raises(exc):
    async def search(query, limit):
        raise exc
    return search


def http_error(status, headers=None):
    request = httpx.Request("GET", "https://x")
    return httpx.HTTPStatusError("e", request=request, response=httpx.Response(status, headers=headers, request=request))


def spec(source, query="caffeine reaction time", **kw) -> SearchSpec:
    return SearchSpec(source=source, query=query, **kw)


def toolkit(tmp_path: Path, reg: SourceRegistry) -> DiscoveryToolkit:
    return DiscoveryToolkit(Settings(output_dir=tmp_path, discovery_cache_hours=0), reg)


# --------------------------------------------------------------------------- adapters
ARXIV_XML = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"><entry>
<id>http://arxiv.org/abs/2401.00001v2</id><title>Caffeine models</title><summary>We found X.</summary>
<published>2024-01-01T00:00:00Z</published><author><name>Ann Lee</name></author><category term="cs.AI"/>
<arxiv:doi>10.1000/ABC</arxiv:doi></entry></feed>"""


def test_arxiv_adapter():
    def handler(request):
        # Title or abstract only: "all:" also matched comments and metadata and let off-topic papers in.
        assert request.url.params["search_query"] == "(ti:caffeine OR abs:caffeine) AND (ti:models OR abs:models)"
        return httpx.Response(200, text=ARXIV_XML)
    with mock_http(handler):
        [got] = asyncio.run(src.search_arxiv_source("caffeine models", 3))
    assert (got.reference_id, got.kind, got.doi) == ("arxiv:2401.00001", SourceKind.PREPRINT, "10.1000/abc")
    assert got.source_ids == {"arxiv": "2401.00001v2"}  # The original, versioned ID is preserved.


def test_arxiv_adapter_drops_papers_that_do_not_use_every_keyword():
    off_topic = ARXIV_XML.replace("</entry>", "</entry><entry><id>http://arxiv.org/abs/2602.15350v1</id>"
                                  "<title>Fine-Tuning LLMs for the Power Grid</title><summary>Grid actions.</summary>"
                                  "<published>2026-02-17T00:00:00Z</published><author><name>B</name></author></entry>")
    with mock_http(lambda request: httpx.Response(200, text=off_topic)):
        got = asyncio.run(src.search_arxiv_source("caffeine models", 3))
    assert [g.reference_id for g in got] == ["arxiv:2401.00001"]


def test_legacy_arxiv_tool_does_not_force_the_ai_category():
    from app.agent.research_agent import search_arxiv
    queries = []

    def handler(request):
        queries.append(request.url.params["search_query"])
        return httpx.Response(200, text=ARXIV_XML)
    state = ReActState(agent_name="ResearchAgent", task="caffeine models")
    with mock_http(handler):
        asyncio.run(search_arxiv({"query": "caffeine models", "max_results": 3}, state))
    assert queries == ["(ti:caffeine OR abs:caffeine) AND (ti:models OR abs:models)"]


def test_a_definition_question_gets_an_encyclopedia_search_once(tmp_path):
    wiki = item("wiki:en.wikipedia.org:1", title="Machine learning", provider="wikipedia", kind=SourceKind.REFERENCE_WORK,
                abstract="Machine learning is a field of study in artificial intelligence concerned with statistical "
                         "algorithms that learn from data and generalise to unseen data.")
    seen: list[str] = []

    async def wikipedia(query, limit):
        seen.append(query)
        return [wiki]
    tk = toolkit(tmp_path, registry(openalex=returns(item()), wikipedia=wikipedia))
    state = ReActState(agent_name="ResearchAgent", task="What is machine learning?")
    questions = [{"text": "What is machine learning, and what defines it?", "perspective": "evidence", "kind": "definition"},
                 {"text": "What are the limitations of machine learning?", "perspective": "critical"}]
    # The model asks only for papers, as it did in every "what is" run before 23 Dec 2026.
    out = asyncio.run(tk.discover({"questions": questions, "searches": [spec("openalex", "machine learning")]}, state))
    assert seen == ["machine learning"] and "wikipedia 'machine learning' [reference_first]" in out["summary"]
    asyncio.run(tk.discover({"searches": [spec("openalex", "machine learning limitations", question=2)]}, state))
    assert seen == ["machine learning"]  # Asked once: the definition question has had its encyclopedia search.


@pytest.mark.parametrize("work_type,source_type,kind", [
    ("article", "journal", SourceKind.PEER_REVIEWED),
    ("preprint", "repository", SourceKind.PREPRINT),
    ("article", None, SourceKind.SCHOLARLY_OTHER),
])
def test_openalex_adapter(work_type, source_type, kind):
    words = ("We found that caffeine improved reaction time in many adults compared with a placebo condition "
             "over several weeks").split()
    work = {
        "id": "https://openalex.org/W1", "title": "Caffeine", "doi": "https://doi.org/10.1234/Q", "type": work_type,
        "abstract_inverted_index": {f"{w}": [i for i, x in enumerate(words) if x == w] for w in words},
        "primary_location": {"source": {"type": source_type}} if source_type else None, "cited_by_count": 7,
    }
    with mock_http(lambda r: httpx.Response(200, json={"results": [work]})):
        [got] = asyncio.run(src.search_openalex_source("caffeine", 3))
    assert (got.reference_id, got.doi, got.kind, got.cited_by_count) == ("W1", "10.1234/q", kind, 7)
    assert got.venue is None  # No invented venue.


def test_crossref_adapter_strips_markup_and_keeps_date_precision():
    work = {"DOI": "10.1234/AbC", "title": ["Caffeine &amp; speed"], "type": "journal-article",
            "abstract": "<jats:title>Abstract</jats:title><jats:p>We found <i>faster</i> responses.</jats:p>",
            "issued": {"date-parts": [[2019, 4]]}, "author": [{"given": "Ann", "family": "Lee"}, {"name": "A Consortium"}]}
    with mock_http(lambda r: httpx.Response(200, json={"message": {"items": [work, {"title": ["No DOI"]}]}})):
        [got] = asyncio.run(src.search_crossref_source("caffeine", 3))
    assert got.title == "Caffeine & speed" and got.abstract == "We found faster responses."
    assert got.published == "2019-04" and got.authors == ["Ann Lee"]
    assert got.doi == "10.1234/abc" and got.cited_by_count is None and got.venue is None


def test_semantic_scholar_adapter_tells_preprints_from_journals():
    def paper(pid, venue, **ids):
        return {"paperId": pid, "title": "T " + pid, "venue": venue, "publicationTypes": ["JournalArticle"],
                "externalIds": ids, "abstract": None, "year": 2021, "authors": [{"name": "Ann Lee"}]}
    data = {"data": [paper("a", "Nature", DOI="10.1234/n"), paper("b", "arXiv.org", ArXiv="2101.00001")]}

    def handler(request):
        assert request.headers["x-api-key"] == "k"
        return httpx.Response(200, json=data)
    with mock_http(handler):
        journal, preprint = asyncio.run(src.search_semantic_scholar_source("t", 3, "k"))
    assert journal.kind == SourceKind.PEER_REVIEWED and preprint.kind == SourceKind.PREPRINT
    assert journal.abstract == "" and preprint.arxiv_id == "2101.00001"  # A missing abstract stays missing.


def test_github_and_hackernews_adapters_return_context_only():
    repo = {"id": 1, "full_name": "a/b", "html_url": "https://github.com/a/b", "description": None, "stargazers_count": 9, "forks_count": 1}
    with mock_http(lambda r: httpx.Response(200, json={"items": [repo, {**repo, "fork": True}]})):
        [gh] = asyncio.run(src.search_github_source("x", 3))
    hit = {"objectID": "5", "title": "Ask HN", "points": 900, "num_comments": 3, "story_text": "<p>hello</p>"}
    with mock_http(lambda r: httpx.Response(200, json={"hits": [hit, {"objectID": "6", "title": None}]})):
        [hn] = asyncio.run(src.search_hackernews_source("x", 3))
    assert gh.kind == SourceKind.IMPLEMENTATION and gh.engagement["stars"] == 9
    assert hn.kind == SourceKind.DISCUSSION and hn.abstract == "hello" and hn.url.endswith("id=5")
    assert not gh.is_academic and not hn.is_academic


def test_default_registry_has_the_eleven_sources():
    assert default_registry(Settings()).names() == [
        "openalex", "openalex_cited", "crossref", "semantic_scholar", "arxiv", "github", "hackernews",
        "wikipedia", "mediawiki", "huggingface", "huggingface_models",
    ]


# --------------------------------------------------------------------------- deduplication and evaluation
def test_identifier_normalisation():
    assert normalize_doi("https://doi.org/10.1037/ABC.1.") == "10.1037/abc.1"
    assert normalize_doi("no doi") is None
    assert normalize_arxiv_id("http://arxiv.org/abs/2401.00001v3") == "2401.00001"


@pytest.mark.parametrize("a,b,same", [
    (dict(doi="10.1/x"), dict(doi="10.1/x", title="Other title entirely"), True),
    (dict(arxiv_id="2401.00001"), dict(arxiv_id="2401.00001", title="Renamed in v2"), True),
    (dict(authors=["Ann Lee"]), dict(authors=["A. Lee"], kind=SourceKind.PREPRINT), True),
    (dict(authors=["Ann Lee"]), dict(authors=["Bob Ray"]), False),  # Same title, different people.
    (dict(title="Editorial", authors=[]), dict(title="Editorial", authors=[]), False),
    (dict(), dict(title="Caffeine and memory in mice"), False),
])
def test_same_work(a, b, same):
    assert is_same_work(item("doi:1", **a), item("doi:2", **b)) is same


def test_merge_prefers_published_version_but_keeps_id_and_never_invents():
    pre = item("arxiv:2401.00001", kind=SourceKind.PREPRINT, venue="arXiv", source_ids={"arxiv": "2401.00001v1"})
    pub = item("doi:10.1/p", venue="Nature", doi="10.1/p", abstract="", source_ids={"crossref": "10.1/p"})
    merged = merge_works(pre, pub)
    assert merged.reference_id == "arxiv:2401.00001" and merged.kind == SourceKind.PEER_REVIEWED and merged.venue == "Nature"
    assert merged.abstract == pre.abstract and merged.cited_by_count is None
    assert set(merged.source_ids) == {"arxiv", "crossref"}
    assert merge_works(pre, pub, freeze_text=True).url == pre.url  # Claims already quote this URL.


def test_independence_groups_papers_by_shared_author():
    a, b, c = item("a", authors=["Ann Lee"]), item("b", authors=["A. Lee", "Bob Ray"]), item("c", authors=["Cy Fox"])
    groups = independent_groups([a, b, c])
    assert groups["a"] == groups["b"] != groups["c"]
    assert not same_author("Ann Lee", "Amy Lee")


def test_quality_is_separate_from_relevance_and_popularity():
    strong = assess(item(title="Sleep in mice: a meta-analysis", abstract="Results showed sleep increased growth in mice by 20%."), TASK, "caffeine")
    hype = assess(item("hn:1", kind=SourceKind.DISCUSSION, engagement={"points": 99999}), TASK, "caffeine reaction time")
    assert hype.relevance > 0.9 > 0.3 > strong.relevance
    assert strong.quality > 0.6 > 0.2 > hype.quality
    preprint = assess(item(kind=SourceKind.PREPRINT), TASK, "caffeine")
    assert assess(item(), TASK, "caffeine").credibility > preprint.credibility
    assert assess(item(published=""), TASK, "caffeine").recency is None


def test_possible_conflict_needs_shared_subject_and_opposite_direction():
    up = "Caffeine improved reaction time in adults."
    assert possible_conflict(up, "Caffeine had no effect on reaction time in adults.")
    assert not possible_conflict(up, "Caffeine increased reaction speed in adults.")
    assert not possible_conflict(up, "Deep sea pressure reduced submersible range.")


# --------------------------------------------------------------------------- execution
def test_partial_failure_keeps_other_results():
    reg = registry(good=returns(item()), bad=raises(ValueError("broken json")), down=raises(http_error(500)))
    out = asyncio.run(DiscoveryExecutor(reg).run([spec("bad"), spec("good"), spec("down"), spec("nope")]))
    assert [r.status for r, _ in out] == ["error", "ok", "error", "error"]
    assert len(out[1][1]) == 1 and "broken json" in out[0][0].error and "Unknown source" in out[3][0].error


def test_search_timeout_and_overall_deadline_keep_finished_results():
    async def slow(query, limit):
        await asyncio.sleep(5)
    reg = registry(good=returns(item()), slow=slow)
    start = time.perf_counter()
    out = asyncio.run(DiscoveryExecutor(reg, search_timeout=0.05).run([spec("slow"), spec("good")]))
    assert [r.status for r, _ in out] == ["timeout", "ok"]
    out = asyncio.run(DiscoveryExecutor(reg, total_timeout=0.05).run([spec("slow"), spec("good")]))
    assert [r.status for r, _ in out] == ["timeout", "ok"]
    assert time.perf_counter() - start < 2


def test_sources_run_concurrently_but_one_source_runs_serially():
    active = {"aa": 0, "bb": 0}
    peak = {"aa": 0, "bb": 0, "all": 0}

    def tracked(name):
        async def search(query, limit):
            active[name] += 1
            peak[name] = max(peak[name], active[name])
            peak["all"] = max(peak["all"], sum(active.values()))
            await asyncio.sleep(0.02)
            active[name] -= 1
            return []
        return search
    reg = registry(aa=tracked("aa"), bb=tracked("bb"))
    asyncio.run(DiscoveryExecutor(reg).run([spec("aa"), spec("aa", "other words"), spec("bb")]))
    assert peak == {"aa": 1, "bb": 1, "all": 2}


def test_rate_limited_source_is_skipped_until_it_recovers():
    calls = []

    async def limited(query, limit):
        calls.append(query)
        raise http_error(429, {"retry-after": "900"})
    reg = registry(aa=limited)
    executor = DiscoveryExecutor(reg)
    first = asyncio.run(executor.run([spec("aa")]))[0][0]
    second = asyncio.run(executor.run([spec("aa", "something else")]))[0][0]
    assert (first.status, second.status, len(calls)) == ("rate_limited", "unavailable", 1)
    reg.get("aa").unavailable_until = 0.0
    assert reg.is_available("aa")


def test_github_quota_403_counts_as_rate_limit():
    reg = registry(github=raises(http_error(403, {"x-ratelimit-remaining": "0"})))
    assert asyncio.run(DiscoveryExecutor(reg).run([spec("github")]))[0][0].status == "rate_limited"


def test_transient_error_is_retried_once():
    answers = [httpx.Response(503), httpx.Response(200, json={"hits": []})]
    with mock_http(lambda r: answers.pop(0)), patch("app.agent.reference_sources.asyncio.sleep", new=AsyncMock()) as pause:
        assert asyncio.run(src.search_hackernews_source("x", 3)) == []
    assert not answers and pause.await_count == 1


def test_cache_replays_successes_and_survives_corruption(tmp_path):
    search = AsyncMock(return_value=[item()])
    cache = SearchCache(tmp_path, ttl_hours=1)
    executor = DiscoveryExecutor(registry(aa=search), cache)
    first = asyncio.run(executor.run([spec("aa")]))[0]
    again = asyncio.run(executor.run([spec("aa", "Caffeine  Reaction time")]))[0]
    assert again[0].cached and again[1] == first[1] and search.await_count == 1
    next(tmp_path.glob("*.json")).write_text("{broken", encoding="utf-8")
    assert not asyncio.run(executor.run([spec("aa")]))[0][0].cached and search.await_count == 2
    assert not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------- planning and completion
def test_planner_picks_sources_by_topic_and_avoids_repeats(tmp_path):
    kit = DiscoveryToolkit(Settings(output_dir=tmp_path))
    assert QueryPlanner.default_questions("Why AI coding agents fail at long tasks")[-1].perspective == "practical"
    psych = "Why does sleep help you remember what you learned?"
    assert topic_pillar(psych).value != "ai_technology_future"
    state = ReActState(task=psych, agent_name="t")
    session = kit.session(state)
    session.questions = QueryPlanner.default_questions(psych)
    first, critical = kit.planner.suggest(session, [1, 2])
    assert first.source == "openalex" and "found" not in first.query and "limitations" in critical.query
    assert is_redundant(spec("aa", "time reaction caffeine"), [spec("aa")]) and not is_redundant(spec("bb"), [spec("aa")])
    kit.registry.record_failure("openalex", "429", retry_after=60)
    assert kit.planner.suggest(session, [1])[0].source != "openalex"


def run_tools(kit, state, *calls):
    async def go():
        return [await getattr(kit, name)(args, state) for name, args in calls]
    return asyncio.run(go())


QUESTIONS = [ResearchQuestion(text="Does caffeine speed up reactions?"),
             ResearchQuestion(text="What limits or contradicts this?", perspective="critical")]


def test_quantity_is_not_completeness(tmp_path):
    """Six papers by one team, with no critical search, do not complete the research."""
    same_team = [item(f"doi:{n}", title=f"Caffeine reaction time trial number {n} {w}", authors=["Ann Lee"])
                 for n, w in enumerate(("alpha", "bravo", "charlie", "delta", "echo", "foxtrot"))]
    kit = toolkit(tmp_path, registry(openalex=returns(*same_team)))
    state = ReActState(task=TASK, agent_name="t")
    run_tools(kit, state, ("discover", {"questions": QUESTIONS, "searches": [spec("openalex")]}),
              ("extract_evidence", {"reference_ids": [f"doi:{n}" for n in range(5)]}))
    report = kit.evaluator.evaluate(kit.session(state))
    assert report.status == "continue" and report.independent_sources == 1
    assert not report.criteria["independent_evidence"] and not report.criteria["critical_view_sought"]


def test_off_subject_finding_does_not_count(tmp_path):
    art = item("doi:art", title="Reaction time of caffeine in art", abstract=(
        "Sculpture is an old craft with many regional schools. We found that engraved shells showed more ornament than beads."))
    kit = toolkit(tmp_path, registry(openalex=returns(art)))
    state = ReActState(task=TASK, agent_name="t")
    run_tools(kit, state, ("discover", {"questions": QUESTIONS, "searches": [spec("openalex")]}),
              ("extract_evidence", {"reference_ids": ["doi:art"]}))
    assert kit.evaluator.evaluate(kit.session(state)).independent_sources == 0


def test_discovery_saturates_only_when_untried_strategies_are_used_up(tmp_path):
    """Two rounds without anything new used to end the search although only the wording had changed (the live
    "What is machine learning?" run). Now low novelty retires a concept; the planner offers a different one until its
    strategies run out, never repeats a concept on a source, and then says why it stopped."""
    kit = toolkit(tmp_path, registry(openalex=returns(item())))
    state = ReActState(task=TASK, agent_name="t")
    ask = lambda q: ("discover", {"questions": QUESTIONS, "searches": [spec("openalex", q)]})  # noqa: E731
    run_tools(kit, state, ask("caffeine reaction time"), ("extract_evidence", {"reference_ids": ["doi:10.1/a"]}),
              ask("coffee alertness"), ask("stimulant psychomotor vigilance"))
    session = kit.session(state)
    report = kit.evaluator.evaluate(session)
    assert report.status == "continue" and report.last_round_novelty == 0.0
    for _ in range(12):
        found = re.search(r"discover (\w+): '([^']+)' \((\w+), question (\d+)\) \[(\w+):", " | ".join(report.next_actions))
        if report.status != "continue" or not found:
            break
        assert found[5] in ("direct", "source_type", "subconcept", "synonym")  # Every suggestion names its strategy.
        run_tools(kit, state, ("discover", {"searches": [
            {"source": found[1], "query": found[2], "perspective": found[3], "question": int(found[4])}]}))
        report = kit.evaluator.evaluate(session)
    assert report.status == "saturated" and report.gaps
    assert report.saturation_reason in ("strategies_exhausted", "budget_exhausted")  # Never "the evidence is missing".
    ran = [(r.source, r.concept) for r in session.records if r.ran]
    assert len(ran) == len(set(ran))

def test_search_budget_is_a_hard_limit(tmp_path):
    search = AsyncMock(return_value=[])
    kit = toolkit(tmp_path, registry(openalex=search))
    state = ReActState(task=TASK, agent_name="t")
    calls = [("discover", {"searches": [spec("openalex", f"word{n}a word{n}b")]}) for n in range(MAX_SEARCHES + 3)]
    run_tools(kit, state, *calls)
    assert search.await_count == MAX_SEARCHES


def test_all_sources_down_is_a_tool_error_that_names_the_causes(tmp_path):
    kit = toolkit(tmp_path, registry(openalex=raises(http_error(429))))
    with pytest.raises(RuntimeError, match="openalex: rate_limited"):
        run_tools(kit, ReActState(task=TASK, agent_name="t"), ("discover", {"searches": [spec("openalex")]}))


# --------------------------------------------------------------------------- full ReAct runs with a scripted Claude
NULL_RESULT = item(
    "doi:10.1/b", title="No caffeine benefit for reaction time in habitual users", authors=["Bob Ray"],
    abstract="Habitual users were tested in a randomized study. Results showed caffeine had no effect on reaction time versus placebo. "
             "However, the small sample limits these conclusions.")


def run_agent(tmp_path, reg, decide, task=TASK, max_iterations=8, judge=None, **settings):
    """The real agent, engine, tools and graph; ``decide(prompt, step)`` stands in for Claude's answers.

    ``judge(schema, prompt)`` answers the evidence judge. Without it the judge fails and wording is used instead.
    """
    prompts: list[str] = []

    async def fake_llm(self, schema, system, user, **kwargs):
        if schema is not ReActDecision:
            if judge is None:
                raise ValueError("no judge in this test")
            return schema.model_validate(judge(schema, user))
        prompts.append(user)
        return ReActDecision.model_validate(decide(user, len(prompts)))

    agent = ResearchAgent(Settings(anthropic_api_key="test", output_dir=tmp_path, discovery_cache_hours=0, **settings))
    agent.discovery.registry = agent.discovery.executor.registry = agent.discovery.planner.registry = reg
    with patch("app.agent.llm.LLMClient.complete_json", new=fake_llm):
        return asyncio.run(agent.run(task, max_iterations=max_iterations)), prompts


def follow_the_gaps(final):
    """Decides only from the latest observation, so it succeeds only if the observation reports the right gaps."""
    def decide(prompt, step):
        if step == 1:
            return {"thought": "start", "action": "discover", "arguments": {
                "questions": [q.model_dump() for q in QUESTIONS], "searches": [spec("openalex").model_dump()]}}
        latest = prompt.rsplit("Observation [", 1)[1]
        if ids := re.search(r"extract_evidence (\[.*?\])", latest):
            return {"thought": "read", "action": "extract_evidence", "arguments": {"reference_ids": json.loads(ids[1].replace("'", '"'))}}
        if found := re.search(r"discover (\w+): '(.*?)' \((\w+), question (\d)\)", latest):
            search = dict(zip(("source", "query", "perspective", "question"), found.groups()))
            return {"thought": "fill the gap", "action": "discover", "arguments": {"searches": [search]}}
        return {"thought": "done", "final": final}
    return decide


def test_agent_adapts_fails_over_and_records_a_contradiction(tmp_path):
    async def semantic_scholar(query, limit):
        return [NULL_RESULT] if "limitations" in query else []
    opinion = item("hn:1", kind=SourceKind.DISCUSSION, title="Caffeine makes reaction time 10x faster", abstract="", engagement={"points": 5000})
    reg = registry(openalex=returns(item(), opinion), semantic_scholar=semantic_scholar, crossref=returns())
    final = {"suggested_hook": "Does coffee really make you faster?"}
    result, _ = run_agent(tmp_path, reg, follow_the_gaps(final))

    assert [s["action"] for s in result.trace] == ["discover", "extract_evidence", "discover", "extract_evidence", None]
    assert result.discovery["searches"][1]["source"] == "semantic_scholar"  # Chosen because the critical question was open.
    assert result.discovery["completion"]["status"] == "complete" and result.stop_reason == "final_answer"
    assert result.discovery["provenance_rate"] == 1.0 and result.discovery["contradictions"] == 1

    brief, graph = result.brief, result.brief.evidence_graph
    assert brief.suggested_hook == "Does coffee really make you faster?"
    assert brief.evidence_metrics.independent_sources == 2 and brief.evidence_metrics.contradicted_claims == 2
    assert any("Sources disagree" in x for x in brief.limitations) and any("small sample" in x for x in brief.limitations)
    assert EvidenceRelation.CONTRADICTS in {e.relation for e in graph.edges}
    source = next(n for n in graph.nodes.values() if n.node_type == EvidenceNodeType.SOURCE)
    assert source.metadata["kind"] == "peer_reviewed" and source.metadata["source_ids"]

    # The popular post is kept for provenance, but cannot support a statement or become a source.
    assert [n.text for n in graph.nodes.values() if n.node_type == EvidenceNodeType.CONTEXT] == [opinion.title]
    assert opinion.url not in {s.url for s in brief.sources}
    verdict = EvidenceGraph.from_research_brief(brief).verify_statement("Caffeine makes reaction time 10x faster for everyone.")
    assert not verdict.supported


def test_model_cannot_inject_claims_through_the_final_answer(tmp_path):
    """A complete, schema-valid brief full of invented claims used to be accepted as evidence."""
    fake = {
        "topic": TASK, "title": "Caffeine doubles speed in 99 studies", "summary": "Invented summary text here.",
        "sources": [{"url": "https://fake.example", "title": "Fake", "relevance": 1.0}],
        "verified_claims": [{"claim": "Caffeine doubles speed.", "source_url": "https://fake.example", "evidence": "Invented."}],
        "audience_relevance": "Everyone", "content_angles": ["Angle"], "suggested_hook": "Is 99 percent of speed coffee?", "confidence": 1.0,
    }

    def decide(prompt, step):
        if step == 1:
            return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}}
        return {"thought": "done", "final": fake}
    result, _ = run_agent(tmp_path, registry(openalex=returns(item())), decide)
    dump = result.brief.model_dump_json()
    assert "fake.example" not in dump and "doubles" not in dump and "99" not in dump
    assert result.brief.sources[0].url == item().url and result.brief.confidence < 0.8


def test_premature_finish_is_rejected_a_limited_number_of_times(tmp_path):
    def decide(prompt, step):
        if step == 1:
            return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}}
        return {"thought": "I am done", "final": {}}
    result, prompts = run_agent(tmp_path, registry(openalex=returns(item())), decide)
    assert [s["status"] for s in result.trace] == ["success", "rejected", "rejected", "final"]
    assert "Not finished yet" in prompts[2] and "extract_evidence" in prompts[2]


def test_rejected_papers_leave_the_evidence(tmp_path):
    reg = registry(openalex=returns(item(), NULL_RESULT))
    final = {"irrelevant_ids": ["doi:10.1/a"]}
    result, _ = run_agent(tmp_path, reg, follow_the_gaps(final))
    assert [s.url for s in result.brief.sources] == [NULL_RESULT.url]


def test_run_without_any_evidence_fails_loudly(tmp_path):
    def decide(prompt, step):
        return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex", f"query{step} text").model_dump()]}}
    with pytest.raises(RuntimeError, match="no usable evidence.*openalex"):
        run_agent(tmp_path, registry(openalex=raises(http_error(429))), decide, max_iterations=3)


def test_single_source_tools_feed_the_same_session(tmp_path):
    work = {"reference_id": "W999", "url": "https://doi.org/10.1234/w999", "title": item().title, "abstract": item().abstract,
            "published": "2020-01-01", "authors": ["Ann Author"], "venue": "J", "cited_by_count": 10, "categories": [], "is_retracted": False}

    def decide(prompt, step):
        return [
            {"thought": "s", "action": "search_references", "arguments": {"query": "caffeine"}},
            {"thought": "s", "action": "extract_reference_claims", "arguments": {"reference_id": "W999"}},
            {"thought": "s", "action": "discover", "arguments": {"searches": [spec("crossref").model_dump()]}},
            {"thought": "s", "action": "extract_evidence", "arguments": {"reference_ids": ["doi:10.1/b"]}},
        ][step - 1] if step <= 4 else {"thought": "done", "final": {}}
    with patch("app.agent.research_agent.query_openalex", new=AsyncMock(return_value=[work])):
        result, _ = run_agent(tmp_path, registry(crossref=returns(item(authors=["A. Author"]), NULL_RESULT)), decide)
    assert {s.url for s in result.brief.sources} == {work["url"], NULL_RESULT.url}
    assert result.discovery["searches"][0]["duplicates"] == 1  # Crossref's copy of W999 is not a second source.


def test_ai_fact_checker_never_sees_context_nodes():
    from app.agent.fact_checker import FactChecker, FactCheckResponse
    from app.schemas import EvidenceGraphData, EvidenceNode

    nodes = {kind: EvidenceNode(id=kind, node_type=kind, text=f"text of {kind}") for kind in ("claim", "context")}
    checker = FactChecker(Settings(anthropic_api_key="test"))
    with patch.object(checker.llm, "complete_json", new=AsyncMock(return_value=FactCheckResponse(verdicts=[]))) as call:
        asyncio.run(checker.check(["Anything."], EvidenceGraphData(nodes=nodes)))
    prompt = call.await_args.args[2]
    assert "text of claim" in prompt and "text of context" not in prompt


def test_one_shared_word_is_not_on_subject(tmp_path):
    task = "Do plants communicate through fungal networks"
    biochar = item("doi:bio", title="Plants, fungal networks and soil amendment", abstract=(
        "Biochar was applied in a pot experiment. We found that the medicinal plant held 30% lower flavonoid levels than controls."))
    kit = toolkit(tmp_path, registry(openalex=returns(biochar)))
    state = ReActState(task=task, agent_name="t")
    run_tools(kit, state, ("discover", {"searches": [spec("openalex", "plants fungal networks")]}),
              ("extract_evidence", {"reference_ids": ["doi:bio"]}))
    assert kit.evaluator.evaluate(kit.session(state)).independent_sources == 0


# --------------------------------------------------------------------------- judging by meaning
HEARTS = "Why do octopuses have three hearts"
ANSWER = item("doi:gills", title="Branchial hearts of Octopus", authors=["Ann Lee"], abstract=(
    "Octopus circulation was recorded in vivo. We found that two branchial hearts increased blood pressure before the gills."))
CONFIRMS = item("doi:gills2", title="Cephalopod circulation", authors=["Cy Fox"], abstract=(
    "Cephalopod circulation was measured. Results showed that the branchial hearts increased pressure to push blood through the gills."))
ANESTHETIC = item("doi:mgcl", title="Anesthetics and the isolated heart of Octopus", authors=["Bob Ray"], abstract=(
    "Hearts of octopuses were isolated in vitro. We found that magnesium chloride decreased the heart rate of octopus hearts."))
STABILIZER = item("doi:surgery", title="Beating heart surgery with the Octopus tissue stabilizer", authors=["Di Roe"], abstract=(
    "Three centers took part in this review of hearts. Results showed that the Octopus stabilizer decreased mortality of patients."))


def hearts_judge(relations=()):
    """Judges like a careful reader; finds its answers by text, because the order of results is not fixed."""
    def judge(schema, prompt):
        if schema is ScreenResponse:
            rows = re.findall(r"^(\d+)\. (.*?) \|", prompt.split("RESULTS:")[1], re.M)
            return {"results": [{"result": n, "fit": "off" if "surgery" in t else "partial" if "Anesthetics" in t else "direct",
                                 "questions": [1]} for n, t in rows]}
        assert schema is EvidenceReview
        rows = dict(re.findall(r"^(C\d+) \[source: .*?\] (.*)$", prompt, re.M))
        find = {key: next((c for c, text in rows.items() if key in text), "C99") for key in ("two branchial", "the branchial", "magnesium")}
        return {"claims": [{"claim": c, "answers": [0, 1, 2] if "gills" in text else []} for c, text in rows.items()],
                "relations": [{**r, "a": find[r["a"]], "b": find[r["b"]]} for r in relations]}
    return judge


def read_all(*ids, final=None):
    def decide(prompt, step):
        if step == 1:
            return {"thought": "s", "action": "discover", "arguments": {"questions": [q.model_dump() for q in QUESTIONS], "searches": [
                spec("openalex", "octopus hearts").model_dump(), spec("crossref", "octopus hearts", perspective="critical").model_dump()]}}
        if step == 2:
            return {"thought": "s", "action": "extract_evidence", "arguments": {"reference_ids": list(ids)}}
        return {"thought": "Multiple independent sources cover everything; the status is complete.", "final": final or {}}
    return decide


AGREE = {"a": "two branchial", "b": "the branchial", "relation": "supports", "point": "Branchial hearts raise pressure for the gills."}


def test_independent_agreement_is_shown_in_the_graph_and_raises_confidence(tmp_path):
    reg = registry(openalex=returns(ANSWER, STABILIZER), crossref=returns(CONFIRMS, ANESTHETIC))
    result, prompts = run_agent(tmp_path, reg, read_all("doi:gills", "doi:gills2", "doi:mgcl"), HEARTS, judge=hearts_judge([AGREE]))
    assert result.stop_reason == "final_answer" and result.discovery["completion"]["status"] == "complete"
    assert "doi:surgery" not in prompts[1]  # Shares "octopus", "three" and "hearts", but is about surgery.
    assert "doi:mgcl#1 [answers NOTHING asked]" in prompts[2]

    graph = result.brief.evidence_graph
    claims = [n for n in graph.nodes.values() if n.node_type == EvidenceNodeType.CLAIM]
    assert {n.source_url for n in claims} == {ANSWER.url, CONFIRMS.url}  # The anesthetic is no evidence for the topic.
    assert all(n.metadata["verification"] == "corroborated" and len(n.metadata["confirmed_by"]) == 1 for n in claims)
    assert AGREE["point"] in {e.evidence for e in graph.edges if e.relation == EvidenceRelation.CORROBORATES}
    assert result.brief.confidence >= 0.7 and any("are confirmed by an independent" in r for r in result.brief.confidence_reasons)


def test_related_papers_that_do_not_answer_the_topic_give_low_confidence(tmp_path):
    """A real run scored 0.74 on two papers about drugs and isolated hearts, linked as 'both study hearts'."""
    vague = {"a": "magnesium", "b": "magnesium", "relation": "supports", "point": "hearts"}
    result, _ = run_agent(tmp_path, registry(openalex=returns(ANESTHETIC), crossref=returns()), read_all("doi:mgcl"), HEARTS,
                          judge=hearts_judge([vague]))
    metrics = result.brief.evidence_metrics
    assert (metrics.independent_sources, metrics.corroborated_claims) == (0, 0)
    assert result.brief.confidence == 0.2 and not result.discovery["completion"]["criteria"]["topic_answered"]


def test_relations_need_two_teams_and_claims_that_answer_something(tmp_path):
    same_team = CONFIRMS.model_copy(update={"authors": ["A. Lee"]})
    off_topic = {"a": "two branchial", "b": "magnesium", "relation": "contradicts", "point": "They differ about octopus hearts."}
    reg = registry(openalex=returns(ANSWER, ANESTHETIC), crossref=returns(same_team))
    result, _ = run_agent(tmp_path, reg, read_all("doi:gills", "doi:gills2", "doi:mgcl"), HEARTS, judge=hearts_judge([AGREE, off_topic]))
    metrics = result.brief.evidence_metrics
    assert (metrics.corroborated_claims, metrics.contradicted_claims, metrics.independent_sources) == (0, 0, 1)
    assert result.brief.confidence <= 0.55


def test_a_rejected_answer_does_not_destroy_evidence(tmp_path):
    """Calling papers irrelevant in an answer that was rejected used to delete them for the rest of the run."""
    def decide(prompt, step):
        if step == 4:
            return {"thought": "done", "final": {}}
        return read_all("doi:gills", "doi:gills2", final={"irrelevant_ids": ["doi:gills2"]})(prompt, step)
    reg = registry(openalex=returns(ANSWER), crossref=returns(CONFIRMS))
    result, prompts = run_agent(tmp_path, reg, decide, HEARTS, judge=hearts_judge([AGREE]))
    assert [s["status"] for s in result.trace] == ["success", "success", "rejected", "final"]
    assert "Without the papers you call irrelevant (doi:gills2)" in prompts[3] and "NOT accepted" in prompts[3]
    assert len(result.brief.sources) == 2 and result.stop_reason == "final_answer"


def test_insisting_on_an_early_stop_is_reported(tmp_path):
    result, prompts = run_agent(tmp_path, registry(openalex=returns(ANSWER, ANESTHETIC), crossref=returns(CONFIRMS)),
                                read_all("doi:gills"), HEARTS, judge=hearts_judge())
    assert result.stop_reason == "final_answer_with_open_gaps" and "open gaps" in result.trace[-1]["observation"]
    assert all(p.count("RESEARCH STATUS:") <= 1 for p in prompts)  # Only the current status is ever shown.


def test_history_labels_rejections_and_drops_old_status():
    state = ReActState(task="t", agent_name="a", steps=[
        ReActStep(index=1, thought="x", action="discover", observation="OLD STATUS\nresults", status_text="OLD STATUS", status="success"),
        ReActStep(index=2, thought="all done", observation="Not finished yet. NEW STATUS", status_text="NEW STATUS", status="rejected")])
    text = state.history_text()
    assert "OLD STATUS" not in text and "results" in text and "NEW STATUS" in text and "Final:" not in text
    assert "NOT accepted" in text and "OLD STATUS" in state.steps[0].observation  # The saved trace stays complete.


def test_judge_failure_stops_the_run_when_fallback_is_off(tmp_path):
    with pytest.raises(LLMFailureError, match="evidence judge"):
        run_agent(tmp_path, registry(openalex=returns(ANSWER), crossref=returns()), read_all("doi:gills"), HEARTS,
                  allow_offline_fallback=False)


def test_confidence_is_capped_by_the_weakest_link():
    def score(independent, corroborated=0, contradicted=0, **kw):
        return evidence_confidence(independent_sources=independent, corroborated=corroborated, contradicted=contradicted,
                                   **{"quality": 1.0, "critical_view": True, **kw})[0]
    assert score(0, 5) == 0.2
    assert score(1, 1) <= 0.55 and score(5) < 0.65 and score(5, 2, 1) <= 0.60 and score(5, 2, judged=False) <= 0.60
    assert score(3, 2) > 0.85 and score(3, 2, coverage=0.3) < score(3, 2)


def test_suggested_queries_name_the_subject(tmp_path):
    """The planner used to suggest 'environmental factors like' and 'forced next-token prediction'."""
    kit = toolkit(tmp_path, registry(openalex=returns(), hackernews=returns()))
    session = kit.session(ReActState(task=HEARTS, agent_name="t"))
    session.questions = [ResearchQuestion(text="How do environmental factors like temperature matter?", perspective=p)
                         for p in ("evidence", "critical", "human")]
    assert all("octopuses" in s.query for s in kit.planner.suggest(session, [1, 2, 3]))


def test_verdicts_are_stable_and_side_agreement_does_not_verify_the_topic(tmp_path):
    """In a live run a claim stopped answering the topic when it was judged a second time."""
    calls = []

    def judge(schema, prompt):
        if schema is ScreenResponse:
            return hearts_judge()(schema, prompt)
        if schema is FocusVerdict:
            return {"helpful": []}  # The narrow per-question check; this test is about the full review.
        if schema is not EvidenceReview:
            return {}  # The synthesis.
        calls.append(prompt)
        names = re.findall(r"^(C\d+) \[", prompt, re.M)
        return {"claims": [{"claim": c, "answers": [0, 1] if len(calls) == 1 else [1]} for c in names],
                "relations": [{"a": "C2", "b": "C3", "relation": "supports", "point": "Both report a pressure rise."}]}

    def decide(prompt, step):
        if step == 3:
            return {"thought": "s", "action": "extract_evidence", "arguments": {"reference_ids": ["doi:gills2", "doi:mgcl"]}}
        return read_all("doi:gills")(prompt, step)
    reg = registry(openalex=returns(ANSWER, ANESTHETIC), crossref=returns(CONFIRMS))
    result, _ = run_agent(tmp_path, reg, decide, HEARTS, judge=judge)
    completion = result.discovery["completion"]
    assert len(calls) == 2 and completion["answered_by"]["0"] == ["doi:gills#1"]  # The first verdict stands.
    assert completion["agreements"] and not completion["criteria"]["cross_checked"]
    assert result.brief.confidence <= 0.55


# --------------------------------------------------------------------------- source safety
def test_retracted_papers_are_dropped_by_doi(tmp_path):
    bad, good = item("doi:bad", doi="10.1234/bad"), item("doi:good", title="Caffeine trial", authors=["Bob Ray"], doi="10.1234/good")

    def handler(request):
        assert request.url.params["filter"] == "doi:10.1234/bad,doi:10.1234/good"
        return httpx.Response(200, json={"message": {"items": [
            {"DOI": "10.1234/BAD", "updated-by": [{"type": "correction"}, {"type": "retraction"}]},
            {"DOI": "10.1234/good", "updated-by": [{"type": "correction"}]}]}})
    kit = toolkit(tmp_path, registry(openalex=returns(bad, good)))
    state = ReActState(task=TASK, agent_name="t")
    with mock_http(handler):
        run_tools(kit, state, ("discover", {"searches": [spec("openalex")]}))
    assert set(kit.session(state).pool) == {"doi:good"}


def test_failed_retraction_check_is_reported(tmp_path):
    kit = toolkit(tmp_path, registry(openalex=returns(item(doi="10.1234/a"))))
    state = ReActState(task=TASK, agent_name="t")
    with mock_http(lambda r: httpx.Response(404)):
        run_tools(kit, state, ("discover", {"searches": [spec("openalex")]}))
    _, report = asyncio.run(kit.build_brief(state, {}))
    assert report.retraction_unchecked == ["10.1234/a"]


def test_semantic_scholar_without_a_key_is_a_last_resort(tmp_path):
    def critical(**kw):
        kit = DiscoveryToolkit(Settings(output_dir=tmp_path, **kw))
        session = kit.session(ReActState(task=HEARTS, agent_name="t"))
        session.questions = QUESTIONS
        return kit.planner.suggest(session, [2])[0].source
    assert critical(semantic_scholar_api_key=None) == "openalex"
    assert critical(semantic_scholar_api_key="k") == "semantic_scholar"


@pytest.mark.parametrize("sentence,is_finding", [
    ("Sections were stained with 0.05% toluidine blue for light microscopy.", False),
    ("The participants were 18 to 65 years old and 52% were women.", False),
    ("Results showed that adults aged 18 to 30 recalled 20% more words than older adults.", True),
])
def test_captions_and_participant_descriptions_are_not_findings(sentence, is_finding):
    from app.agent.reference_sources import finding_strength
    assert (finding_strength(sentence) > 0) is is_finding


def test_backup_main_paper_is_an_overview_about_the_topic(tmp_path):
    kit = toolkit(tmp_path, registry())
    session = kit.session(ReActState(task=TASK, agent_name="t"))
    text = "We found that caffeine improved reaction time. "
    for ref, fit, abstract in (("narrow", 0.6, "A randomized controlled trial. " + text), ("study", 0.9, "An experiment. " + text),
                               ("overview", 0.9, "This review covers many studies. " + text)):
        session.add(item(ref, title=f"Caffeine {ref}", abstract=abstract, authors=[f"A {ref}"]), TASK, fit=fit)
    assert max(session.pool.values(), key=session.main_paper_rank).reference_id == "overview"


@pytest.mark.parametrize("settings,key", [
    (dict(llm_provider="anthropic", anthropic_api_key=None), "ANTHROPIC_API_KEY"),
    (dict(llm_provider="gemini", gemini_api_key="bad"), "GEMINI_API_KEY"),
])
def test_missing_or_refused_sign_in_gives_a_clear_message(settings, key):
    from app.agent.llm import LLMClient
    client = LLMClient(Settings(**settings))
    no_sign_in = AsyncMock(side_effect=TypeError("Could not resolve authentication method"))
    refused = httpx.Response(400, text="API key not valid", request=httpx.Request("POST", "https://x"))
    with patch.object(client, "_anthropic_client") as sdk, patch.object(client, "_openai_client") as http:
        sdk.return_value.messages.create = no_sign_in
        http.return_value.post = AsyncMock(return_value=refused)
        with pytest.raises(LLMFailureError, match=f"Set a valid {key} in .env"):
            asyncio.run(client.complete_json(ScreenResponse, "s", "u"))


def test_opposite_results_on_the_topic_are_a_contradiction(tmp_path):
    """In a live run on a disputed topic, papers for and against were read and no conflict was reported."""
    def judge(schema, prompt):
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "direct"}, {"result": 2, "fit": "direct"}]}
        if schema is FocusVerdict:  # The topic check: both trials are about exactly caffeine and reaction time.
            return {"helpful": re.findall(r"^(C\d+) ", prompt.split("CLAIMS:")[1], re.M)}
        rows = re.findall(r"^(C\d+) \[source: .*?\] (.*)$", prompt, re.M)
        return {"claims": [{"claim": c, "topic": "against" if "no effect" in text else "for"} for c, text in rows]}

    def decide(prompt, step):
        return read_all("doi:10.1/a", "doi:10.1/b")(prompt, step)
    result, _ = run_agent(tmp_path, registry(openalex=returns(item()), crossref=returns(NULL_RESULT)), decide, judge=judge)
    assert result.discovery["contradictions"] == 1 and result.discovery["completion"]["criteria"]["cross_checked"]
    assert any("Sources disagree" in x for x in result.brief.limitations) and result.brief.confidence <= 0.60


def test_what_other_studies_suggest_is_not_the_papers_own_result():
    from app.agent.discovery.judge import SECOND_HAND
    assert SECOND_HAND.search("That is, several studies suggest that bilinguals perform better.")
    assert not SECOND_HAND.search("Our results show that bilinguals performed better than in earlier work.")


def test_open_questions_get_a_focused_check(tmp_path):
    """Live run: calibration results never counted for the calibration question, because one review judged every
    claim against every question at once. An open question is now checked on its own; answers are only added."""
    focus_prompts = []
    base = hearts_judge()

    def judge(schema, prompt):
        if schema is FocusVerdict:
            focus_prompts.append(prompt)
            names = dict(re.findall(r"^(C\d+) (.*)$", prompt.split("CLAIMS:")[1], re.M))
            return {"helpful": [c for c, text in names.items() if "magnesium" in text]}
        if schema is EvidenceReview:
            verdict = base(schema, prompt)
            for c in verdict["claims"]:
                c["answers"] = [a for a in c["answers"] if a != 2]  # The broad review misses Q2.
            return verdict
        if schema is ScreenResponse:
            return base(schema, prompt)
        return {}

    reg = registry(openalex=returns(ANSWER, ANESTHETIC), crossref=returns(CONFIRMS))
    result, _ = run_agent(tmp_path, reg, read_all("doi:gills", "doi:mgcl"), HEARTS, judge=judge)
    answered = result.discovery["completion"]["answered_by"]
    assert focus_prompts and all("QUESTION:" in p for p in focus_prompts)
    assert answered.get("2") == ["doi:mgcl#1"] and "doi:mgcl#1" not in answered.get("0", [])
    decision = result.discovery["decision"]
    assert decision["state"] in ("complete", "partially_complete", "saturated") and result.discovery["audit"]["checks_run"]


# --------------------------------------------------------------------------- narrow sources (live runs, 23 Dec 2026)
def _scope_session(task, questions):
    session = DiscoverySession(task=task)
    session.set_questions([ResearchQuestion(**q) for q in questions])
    return session


LLM_QUESTIONS = [
    {"text": "What is a Large Language Model and how is it defined?", "perspective": "evidence", "kind": "definition"},
    {"text": "What are the main types or architectures of LLMs?", "perspective": "evidence", "kind": "taxonomy"},
]


@pytest.mark.parametrize("title,kind,narrow", [
    ("A Survey of Large Language Models for Arabic Language and its Dialects", SourceKind.PREPRINT, ["arabic"]),
    ("The State of Large Language Models for African Languages: Progress and Challenges", SourceKind.PREPRINT, ["african"]),
    ("Challenging the Abilities of Large Language Models in Italian: a Community Initiative", SourceKind.PREPRINT, ["italian"]),
    ("Opportunities and Challenges of Large Language Models for Low-Resource Languages", SourceKind.PREPRINT, ["resource"]),
    ("Survey of different Large Language Model Architectures: Trends, Benchmarks, and Challenges", SourceKind.PREPRINT, []),
    ("A Systematic Survey and Critical Review on Evaluating Large Language Models: Challenges", SourceKind.PREPRINT, []),
    ("A Survey of Large Language Models", SourceKind.PEER_REVIEWED, []),
    ("Large language model", SourceKind.REFERENCE_WORK, []),
    ("List of large language models", SourceKind.REFERENCE_WORK, []),
    ("Reasoning model", SourceKind.REFERENCE_WORK, ["reasoning"]),
])
def test_narrow_sources_are_recognised_by_how_their_title_narrows_the_subject(title, kind, narrow):
    session = _scope_session("What is an LLM?", LLM_QUESTIONS)
    assert session.narrow(item(title=title, kind=kind)) == narrow


@pytest.mark.parametrize("title,narrow", [
    ("Machine learning", []),
    ("Quantum machine learning", ["quantum"]),
    ("Attention (machine learning)", ["attention"]),
    ("Neural network (machine learning)", ["neural", "network"]),
    ("Federated learning", ["federated"]),
    ("Reinforcement learning from human feedback", ["reinforcement", "human", "feedback"]),
])
def test_narrow_reference_articles(title, narrow):
    session = _scope_session("What is machine learning?", [
        {"text": "What is the formal definition of machine learning?", "perspective": "evidence", "kind": "definition"}])
    assert session.narrow(item(title=title, kind=SourceKind.REFERENCE_WORK)) == narrow


def test_a_qualifier_the_person_asked_about_is_not_narrow():
    session = _scope_session("How are large language models used for Arabic?", [
        {"text": "How well do large language models handle Arabic dialects?", "perspective": "evidence"}])
    assert session.narrow(item(title="A Survey of Large Language Models for Arabic Language and its Dialects",
                               kind=SourceKind.PREPRINT)) == []


def test_scope_applies_only_to_definition_tasks():
    session = _scope_session("Does caffeine improve reaction time?", [
        {"text": "Does caffeine shorten reaction time in adults?", "perspective": "evidence"}])
    assert session.narrow(item(title="Caffeine and reaction time in older adults", kind=SourceKind.PEER_REVIEWED)) == []


def test_a_narrow_source_answers_its_sub_question_but_never_the_topic_or_definition():
    session = _scope_session("What is an LLM?", LLM_QUESTIONS)
    african = item("arxiv:2506.02280", title="The State of Large Language Models for African Languages", kind=SourceKind.PREPRINT)
    main = item("wiki:en.wikipedia.org:73248112", title="Large language model", kind=SourceKind.REFERENCE_WORK)
    session.pool = {african.reference_id: african, main.reference_id: main}
    session.answers = {"arxiv:2506.02280#1": {0, 1, 2}, "wiki:en.wikipedia.org:73248112#1": {0, 1}}
    session.limit_narrow_answers()
    assert session.answers == {"arxiv:2506.02280#1": {2}, "wiki:en.wikipedia.org:73248112#1": {0, 1}}
    relevance, why, by = session.judgements[("arxiv:2506.02280#1", 0)]
    assert (relevance, by) == ("rejected", "scope") and "african" in why


def test_narrow_sources_rank_below_central_ones_and_are_labelled(tmp_path):
    session = _scope_session("What is an LLM?", LLM_QUESTIONS)
    narrow = item("arxiv:1", title="A Survey of Large Language Models for Arabic Language", kind=SourceKind.PREPRINT)
    broad = item("arxiv:2", title="A Survey of Large Language Models", kind=SourceKind.PREPRINT)
    for x in (narrow, broad):
        session.assessments[x.reference_id] = SourceAssessment(relevance=0.9, quality=0.6, credibility=0.5,
                                                               methodology="review", evidence_strength=0.5)
    assert session.rank(broad) > session.rank(narrow)
    assert "NARROW (arabic)" in DiscoveryToolkit._line(session, narrow) and "NARROW" not in DiscoveryToolkit._line(session, broad)


def test_overview_strategies_try_the_most_cited_works_first(tmp_path):
    session = _scope_session("What is an LLM?", LLM_QUESTIONS + [
        {"text": "What are the main limitations of large language models?", "perspective": "critical"}])
    planner = toolkit(tmp_path, registry(openalex=returns())).planner
    for number in range(1, len(session.questions) + 1):
        strategies = {s.name: s for s in planner.strategies(session, number)}
        kind = session.questions[number - 1].kind
        if kind == "definition":
            assert strategies["direct"].sources[0] == "wikipedia"  # The encyclopedia still comes first.
        assert strategies["source_type"].sources[:2] in (("openalex_cited", "arxiv"), ("openalex_cited", "semantic_scholar"),
                                                         ("mediawiki", "wikipedia")), (kind, strategies["source_type"].sources)
        assert "openalex_cited" in strategies["source_type"].sources


def test_most_cited_search_sorts_by_citations_and_needs_every_keyword():
    from app.agent.topic_signals import search_cited_works

    def handler(request):
        params = request.url.params
        assert params["sort"] == "cited_by_count:desc"
        assert "title_and_abstract.search:large language model survey" in params["filter"]
        assert "cited_by_count:>49" in params["filter"]
        return httpx.Response(200, json={"results": []})
    with mock_http(handler):
        assert asyncio.run(search_cited_works("large language model survey")) == []
