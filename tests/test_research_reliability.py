"""Regression tests for the six failures of the live "What is machine learning?" investigation
(docs/research/AgentOS-3.1-ML-Investigation-Diagnosis.md), the provider error handling and the new sources.

Everything here is mocked: no network, no model quota.
"""

import asyncio
import json
import re
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import BaseModel

from app.agent.discovery.domains import match_domain
from app.agent.discovery.judge import EvidenceReview, FocusVerdict, ScreenResponse
from app.agent.discovery.models import CompletionReport, DiscoveryReport, ResearchQuestion, SourceKind
from app.agent.discovery.outcome import ResearchController
from app.agent.discovery.planning import answer_type, concept_key, is_redundant, validate_plan
from app.agent.discovery.session import MAX_SEARCHES, DiscoveryToolkit
from app.agent.discovery.sources import (
    default_registry,
    search_huggingface_models_source,
    search_huggingface_papers_source,
    search_mediawiki_source,
)
from app.agent.discovery.analysis import independent_groups, is_same_work
from app.agent.llm import LLMClient, LLMFailureError, ProviderError
from app.agent.react.state import ReActState
from app.config import Settings
from test_discovery import item, mock_http, registry, returns, run_agent, run_tools, spec, toolkit

ML = "what is a Machine Learning ?"
# The four questions the agent proposed in the live run (event 813).
LIVE_QUESTIONS = [
    ResearchQuestion(text="What is the core definition and mechanism of machine learning?", perspective="evidence"),
    ResearchQuestion(text="What are the major limitations and failure modes of machine learning systems?", perspective="critical"),
    ResearchQuestion(text="How is machine learning applied in practical real-world scenarios?", perspective="practical"),
    ResearchQuestion(text="How do human-machine interactions shape the adoption and understanding of machine learning?",
                     perspective="human"),
]
BLURB = item(
    "W3208674021", title="Machine Learning", kind=SourceKind.SCHOLARLY_OTHER, authors=["Ethem Alpaydin"],
    abstract="A concise overview of machine learning—computer programs that learn from data—the basis of such "
             "applications as voice recognition and driverless cars.",
)


# --------------------------------------------------------------------------- A. planning
def test_the_live_plan_has_one_definition_question_and_an_optional_human_question():
    plan = validate_plan(ML, LIVE_QUESTIONS)
    kinds = [q.kind for q in plan.questions]
    assert kinds.count("definition") == 1  # The planner used to add a second, overlapping definition question.
    assert plan.questions[0].text == LIVE_QUESTIONS[0].text
    human = next(q for q in plan.questions if "human-machine" in q.text)
    assert human.kind == "context" and not human.required  # It used to be a required "mechanism" question.
    mechanism = next(q for q in plan.questions if q.kind == "mechanism")
    assert mechanism.added_by == "planner" and "learn from data" in mechanism.text  # Worded by the ML domain.
    assert all(q.purpose for q in plan.questions)


def test_overlapping_agent_questions_are_dropped_with_a_note():
    plan = validate_plan("What is deep learning?", [
        ResearchQuestion(text="What is deep learning, and what defines it?"),
        ResearchQuestion(text="What is the definition of deep learning?"),
        ResearchQuestion(text="What are the limitations of deep learning?", perspective="critical"),
        ResearchQuestion(text="What are the main limitations of deep learning?", perspective="critical"),
    ])
    assert [q.kind for q in plan.questions].count("definition") == 1
    assert [q.kind for q in plan.questions].count("limitation") == 1
    assert sum("overlapping" in n for n in plan.notes) == 2


@pytest.mark.parametrize("text, kind, required", [
    ("What is the core definition and mechanism of machine learning?", "definition", True),
    ("How do human-machine interactions shape the adoption of machine learning?", "context", False),
    ("What are the main types of machine learning?", "taxonomy", False),
    ("How does a machine learning system learn from data?", "mechanism", True),
    ("What has been found about sleep and what people learned?", "context", False),  # "people" = social context
    ("What has been found about sleep and memory?", "empirical", True),
])
def test_questions_are_classified_by_everything_they_ask(text, kind, required):
    q = next(x for x in validate_plan("What is machine learning?", [ResearchQuestion(text=text)]).questions if x.text == text)
    assert (q.kind, q.required) == (kind, required)


@pytest.mark.parametrize("task, expected", [
    ("What is machine learning?", "Machine Learning"), ("What is a large language model?", "Large Language Models"),
    ("How does attention work in Transformers?", "Deep Learning"), ("What is AI alignment?", "AI Safety and Alignment"),
    ("What are the limitations of current AI agents?", "AI Agents"), ("Why do octopuses have three hearts?", None),
])
def test_the_domain_taxonomy_matches_the_most_specific_domain(task, expected):
    domain = match_domain(task)
    assert (domain.name if domain else None) == expected


def test_a_question_about_limits_is_an_explanation_not_a_definition():
    assert answer_type("What are the limitations of current AI agents?") == "explanation"
    assert answer_type("What is overfitting?") == "definition"


# --------------------------------------------------------------------------- B / D. discovery and adaptation
def test_reworded_queries_share_one_concept():
    subject = {"machine", "learning"}
    keys = {concept_key(q, subject) for q in (
        "machine learning limitations failure modes", "machine learning major limitations", "machine learning limitations")}
    assert keys == {"limitation"}
    assert concept_key("machine learning overfitting generalization", subject) != "limitation"
    first = spec("openalex", "machine learning limitations failure modes")
    assert is_redundant(spec("openalex", "machine learning major limitations"), [first], subject)
    assert not is_redundant(spec("arxiv", "machine learning major limitations"), [first], subject)  # Another provider.


def _ml_kit(tmp_path, **sources):
    kit = toolkit(tmp_path, registry(**sources))
    state = ReActState(task=ML, agent_name="t")
    return kit, state


OFF_TOPIC = item("doi:10.1/off", title="Wear of railway brake pads in winter", authors=["Zed Q"],
                 abstract="Brake pad wear was measured on forty trains in winter service. Wear rose with humidity.")


def test_the_live_search_sequence_adapts_instead_of_rewording(tmp_path):
    """Live: three rewordings of 'limitations' found nothing, and the agent was told 'use other terms'."""
    kit, state = _ml_kit(tmp_path, openalex=returns(OFF_TOPIC), arxiv=returns(OFF_TOPIC), semantic_scholar=returns(OFF_TOPIC))
    q3 = 3  # The limitations question in the validated plan.
    first = {"questions": [q.model_dump() for q in LIVE_QUESTIONS], "searches": [
        spec("openalex", "machine learning limitations failure modes", perspective="critical", question=q3).model_dump()]}
    reworded = {"searches": [spec("openalex", "machine learning major limitations", perspective="critical", question=q3).model_dump()]}
    other = {"searches": [spec("arxiv", "machine learning limitations", perspective="critical", question=q3).model_dump()]}
    out = run_tools(kit, state, ("discover", first), ("discover", reworded), ("discover", other))
    session = kit.session(state)
    assert "skipped" in out[1]["summary"] and "repeats an earlier search" in out[1]["summary"]
    assert "limitation" in session.exhausted_concepts()
    # The off-topic result is logged with its reason, so a wrong rejection can be found afterwards.
    assert session.rejected and session.rejected[0]["title"].startswith("Wear of railway") and session.rejected[0]["reason"]
    report = kit.evaluator.evaluate(session)
    nxt = [a for a in report.next_actions if f"question {q3})" in a]
    assert nxt and "limitations'" not in nxt[0] and re.search(r"\[(source_type|subconcept|synonym):", nxt[0])
    strategies = kit.planner.strategies(session, q3)
    assert any(s.name == "subconcept" and "overfitting" in s.query for s in strategies)
    # Now the agent repeats the exhausted concept on yet another provider: it is skipped with the reason.
    again = run_tools(kit, state, ("discover", {"searches": [
        spec("semantic_scholar", "machine learning limitations", perspective="critical", question=q3).model_dump()]}))
    assert "already found nothing new" in again[0]["summary"]


def test_zero_results_lead_to_a_different_concept(tmp_path):
    kit, state = _ml_kit(tmp_path, openalex=returns(), arxiv=returns())
    run_tools(kit, state, ("discover", {"questions": [q.model_dump() for q in LIVE_QUESTIONS], "searches": [
        spec("openalex", "machine learning limitations", perspective="critical", question=3).model_dump(),
        spec("arxiv", "machine learning limitations", perspective="critical", question=3).model_dump()]}))
    session = kit.session(state)
    suggestion = kit.planner.suggest(session, [3])[0]
    assert concept_key(suggestion.query, session.subject) != "limitation"


def test_a_spent_search_budget_saturates_with_its_reason(tmp_path):
    kit, state = _ml_kit(tmp_path, openalex=returns(OFF_TOPIC))
    run_tools(kit, state, ("discover", {"questions": [q.model_dump() for q in LIVE_QUESTIONS],
                                        "searches": [spec("openalex", "machine learning").model_dump()]}))
    session = kit.session(state)
    session.records += [session.records[0].model_copy(update={"query": f"q{n}"}) for n in range(MAX_SEARCHES)]
    report = kit.evaluator.evaluate(session)
    assert (report.status, report.saturation_reason) == ("saturated", "budget_exhausted")


# --------------------------------------------------------------------------- C. evidence evaluation
def _judge_patch(judge):
    async def fake(self, schema, system, user, **kwargs):
        return schema.model_validate(judge(schema, user))
    return patch("app.agent.llm.LLMClient.complete_json", new=fake)


def test_one_weak_claim_no_longer_answers_four_questions(tmp_path):
    """Live: the blurb was accepted as answering the topic, Q1, Q2 and Q5 (human-machine interaction)."""
    asked = []

    def judge(schema, prompt):
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "direct", "questions": [1, 2]}]}
        if schema is EvidenceReview:
            return {"claims": [{"claim": c, "topic": "explains", "answers": [1, 2, 5]}
                               for c in re.findall(r"^(C\d+) \[", prompt, re.M)], "relations": []}
        if schema is FocusVerdict:
            question = re.search(r"QUESTION: (.*)", prompt)[1]
            asked.append(question)
            if question.startswith("What is the core definition"):
                return {"helpful": ["C1"], "reasons": {"C1": "defines ML as programs that learn from data"}}
            if "learn from data" in question:
                return {"partial": ["C1"], "reasons": {"C1": "names learning from data, not how"}}
            return {"helpful": []}
        return {}

    kit = toolkit(tmp_path, registry(openalex=returns(BLURB)))
    kit.judge.llm = LLMClient(Settings(anthropic_api_key="test"))
    state = ReActState(task=ML, agent_name="t")
    with _judge_patch(judge):
        run_tools(kit, state, ("discover", {"questions": [q.model_dump() for q in LIVE_QUESTIONS],
                                            "searches": [spec("openalex", "machine learning").model_dump()]}),
                  ("extract_evidence", {"reference_ids": ["W3208674021"]}))
        _, report = asyncio.run(kit.build_brief(state, {}))
    session = kit.session(state)
    label = "W3208674021#1"
    assert session.answers[label] == {0, 1, 2}  # Q5 was not confirmed when checked on its own.
    claim = next(c for c in report.claims if c.label == label)
    verdicts = {a.question: (a.relevance, a.judged_by) for a in claim.assessments}
    assert verdicts[1] == ("answers", "confirmation") and verdicts[2] == ("partial", "confirmation")
    assert verdicts[5] == ("rejected", "confirmation") and all(a.reason for a in claim.assessments)
    assert claim.strength == "contextual"  # Background text, not a result.
    from app.agent.discovery.outcome import question_outcomes
    q2 = next(q for q in question_outcomes(report) if q.number == 2)
    assert q2.status == "partially_answered"


# --------------------------------------------------------------------------- E. saturation is not completion
def _report(status, reason=None, topic=True):
    criteria = {"topic_answered": topic, "questions_covered": False}
    return DiscoveryReport(
        questions=[ResearchQuestion(text="What is machine learning really?")],
        completion=CompletionReport(status=status, criteria=criteria, required_criteria=list(criteria),
                                    saturation_reason=reason, answered_by={"0": ["x#1"]} if topic else {}),
    )


def test_exhausted_strategies_are_not_completion_and_not_insufficient_evidence():
    decided = ResearchController.decide(_report("saturated", "strategies_exhausted"), "final_answer")
    assert decided.state == "saturated" and "says nothing about whether" in decided.reasons[0]
    decided = ResearchController.decide(_report("saturated", "evidence_insufficient"), "final_answer")
    assert decided.state == "insufficient_evidence"


# --------------------------------------------------------------------------- F. provider failures
class Out(BaseModel):
    title: str


def _call(responses, settings=None):
    requests, queue = [], iter(responses)

    def handler(request):
        requests.append(request)
        nxt = next(queue)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sleep = AsyncMock()
    settings = settings or Settings(llm_provider="gemini", gemini_api_key="g-secret-key-123", openai_api_key=None)
    with patch.object(LLMClient, "_openai_client", return_value=client), patch("app.agent.llm.asyncio.sleep", sleep):
        try:
            result = asyncio.run(LLMClient(settings).complete_json(Out, "sys", "user", max_tokens=500))
        except Exception as exc:  # noqa: BLE001 - returned for assertions
            result = exc
    return result, requests, [c.args[0] for c in sleep.await_args_list]


def test_http_400_is_reported_with_the_providers_reason_and_not_retried():
    body = {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                      "message": "Invalid JSON payload received. Unknown name \"foo\". key=g-secret-key-123"}}
    result, requests, sleeps = _call([httpx.Response(400, json=body)])
    assert isinstance(result, ProviderError) and result.category == "invalid_request" and result.status == 400
    assert "INVALID_ARGUMENT" in str(result) and "Unknown name" in str(result)
    assert "g-secret-key-123" not in str(result) and "g-secret-key-123" not in json.dumps(result.details())
    assert (len(requests), sleeps) == (1, [])
    assert result.details()["provider"] == "gemini" and result.details()["latency_ms"] is not None


def test_google_bad_key_is_an_authentication_failure():
    result, requests, _ = _call([httpx.Response(400, json={"error": {"message": "API key not valid. Please pass a valid API key."}})])
    assert isinstance(result, ProviderError) and result.category == "authentication" and len(requests) == 1


@pytest.mark.parametrize("responses, category", [
    ([httpx.Response(429, json={"error": {"message": "slow down"}})] * 5, "rate_limit"),
    ([httpx.Response(503, json={"error": {"message": "overloaded"}})] * 5, "server"),
    ([httpx.ReadTimeout("slow")] * 5, "timeout"),
    ([httpx.Response(200, json={"unexpected": True})] * 5, "malformed_response"),
    ([httpx.Response(200, json={"choices": [{"message": {}, "finish_reason": "stop"}]})] * 5, "empty_response"),
])
def test_transient_failures_are_retried_within_a_bound_then_classified(responses, category):
    result, requests, sleeps = _call(responses)
    assert isinstance(result, ProviderError) and result.category == category
    assert len(requests) == 5 and len(sleeps) == 4 and result.attempts == 5


def test_a_transient_failure_followed_by_an_answer_succeeds():
    ok = httpx.Response(200, json={"choices": [{"message": {"content": '{"title": "Hi"}'}, "finish_reason": "stop"}]})
    result, requests, _ = _call([httpx.ReadTimeout("slow"), httpx.Response(503), ok])
    assert result == Out(title="Hi") and len(requests) == 3


def test_offline_fallback_keeps_the_classification():
    client = LLMClient(Settings(llm_provider="gemini", gemini_api_key="k", allow_offline_fallback=False))
    with pytest.raises(ProviderError) as caught:
        client.offline_fallback("ResearchAgent evidence judge", ProviderError("server", "gemini", "m", "down", 503))
    assert caught.value.category == "server" and "evidence judge" in str(caught.value)


def _fails_at(step_number, *steps):
    """Scripted decisions; at ``step_number`` the provider answers HTTP 400."""
    def decide(prompt, step):
        if step == step_number:
            raise ProviderError("invalid_request", "gemini", "gemini-3.5-flash-lite",
                                "INVALID_ARGUMENT: Request contains an invalid argument.", status=400)
        return steps[step - 1]
    return decide


CAFFEINE = item("doi:10.1/a")


def test_a_provider_failure_keeps_the_partial_investigation(tmp_path):
    """Live: a 400 on the 8th decision discarded 2 sources and 3 claims, and the run was marked failed."""
    steps = [
        {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}},
        {"thought": "s", "action": "extract_evidence", "arguments": {"reference_ids": ["doi:10.1/a"]}},
    ]
    result, _ = run_agent(tmp_path, registry(openalex=returns(CAFFEINE)), _fails_at(3, *steps))
    assert result.stop_reason == "provider_failure"
    decision = result.discovery["decision"]
    assert decision["stop_cause"] == "model_failure" and decision["state"] in ("partially_complete", "blocked")
    assert decision["state"] != "complete" and "model provider failed" in decision["reasons"][0]
    assert result.discovery["claims"]  # The extracted evidence survived.
    assert any("Provider failure (invalid_request)" in s["observation"] for s in result.trace)


def test_a_provider_failure_before_any_evidence_names_the_provider_error(tmp_path):
    with pytest.raises(LLMFailureError, match="invalid_request, HTTP 400"):
        run_agent(tmp_path, registry(openalex=returns(CAFFEINE)), _fails_at(1))


def test_after_a_provider_failure_no_further_model_call_is_made(tmp_path):
    calls = []

    def judge(schema, prompt):
        calls.append(schema.__name__)
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "direct", "questions": [1]}]}
        if schema is EvidenceReview:
            return {"claims": [{"claim": "C1", "topic": "for", "answers": [1]}], "relations": []}
        return {"helpful": []}

    steps = [
        {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}},
        {"thought": "s", "action": "extract_evidence", "arguments": {"reference_ids": ["doi:10.1/a"]}},
    ]
    result, _ = run_agent(tmp_path, registry(openalex=returns(CAFFEINE)), _fails_at(3, *steps), judge=judge)
    before = len(calls)
    assert result.discovery["synthesis"]["written_by"] == "evidence_only"
    assert len(calls) == before and "SynthesisDraft" not in calls


# --------------------------------------------------------------------------- new sources
WIKI_RESPONSE = {"query": {"pages": [
    {"pageid": 2, "title": "Mercury (disambiguation)", "index": 3, "extract": "Mercury may refer to: a planet, an element, a god and more things."},
    {"pageid": 7, "title": "Neural network (machine learning)", "index": 2, "fullurl": "https://en.wikipedia.org/wiki/NN",
     "extract": "In machine learning, a neural network is a computational model inspired by biological neural networks.",
     "revisions": [{"timestamp": "2026-11-30T10:00:00Z"}]},
    {"pageid": 9, "title": "Machine learning", "index": 1, "fullurl": "https://en.wikipedia.org/wiki/Machine_learning",
     "extract": "Machine learning (ML) is a field of study in artificial intelligence concerned with statistical algorithms "
                "that can learn from data and generalize to unseen data.",
     "revisions": [{"timestamp": "2026-12-01T10:00:00Z"}]},
]}}


def test_wikipedia_results_are_ranked_reference_works_without_a_publication_date():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=WIKI_RESPONSE)

    with mock_http(handler):
        items = asyncio.run(search_mediawiki_source("https://en.wikipedia.org/w/api.php", "wikipedia", "machine learning", 3))
    params = seen[0].url.params
    assert (params["action"], params["generator"], params["gsrsearch"], params["exintro"]) == ("query", "search", "machine learning", "1")
    assert [i.title for i in items] == ["Machine learning", "Neural network (machine learning)"]  # Index order; no disambiguation.
    first = items[0]
    assert first.kind == SourceKind.REFERENCE_WORK and first.is_academic and first.provider == "wikipedia"
    assert first.published == "" and first.updated == "2026-12-01" and first.authors == ["Wikipedia contributors"]
    assert first.reference_id == "wiki:en.wikipedia.org:9"
    # Two pages of one wiki are one team: never independent confirmation of each other.
    assert len(set(independent_groups(items).values())) == 1


def test_mediawiki_reads_textbook_opening_text_from_any_wiki():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"query": {"pages": [{"pageid": 5, "title": "Machine Learning/Unsupervised Learning", "index": 1,
            "extract": "Unsupervised learning is a framework in machine learning where algorithms learn patterns from unlabeled data."}]}})

    with mock_http(handler):
        items = asyncio.run(search_mediawiki_source("https://en.wikibooks.org/w/api.php", "mediawiki", "unsupervised learning", 3, intro_only=False))
    assert seen[0].url.host == "en.wikibooks.org" and "exintro" not in seen[0].url.params and seen[0].url.params["exchars"] == "1500"
    assert items[0].authors == ["Wikibooks contributors"] and items[0].venue == "Wikibooks"


def test_huggingface_papers_merge_with_arxiv_and_models_are_context_only():
    def handler(request):
        if request.url.path == "/api/papers/search":
            return httpx.Response(200, json=[{"paper": {
                "id": "1706.03762", "title": "Attention Is All\n  You Need", "summary": "The dominant sequence transduction models ...",
                "publishedAt": "2017-06-12T17:57:34.000Z", "upvotes": 90,
                "authors": [{"name": "Ashish Vaswani"}, {"name": "Hidden Person", "hidden": True}]}}])
        return httpx.Response(200, json=[{"id": "google-bert/bert-base-uncased", "downloads": 27, "likes": 3,
                                          "pipeline_tag": "fill-mask", "library_name": "transformers",
                                          "tags": ["bert", "arxiv:1810.04805"], "createdAt": "2022-03-02T23:29:04.000Z"}])

    with mock_http(handler):
        papers = asyncio.run(search_huggingface_papers_source("attention", 3))
        models = asyncio.run(search_huggingface_models_source("bert", 3))
    paper = papers[0]
    assert paper.reference_id == "arxiv:1706.03762" and paper.kind == SourceKind.PREPRINT and paper.published == "2017-06-12"
    assert paper.title == "Attention Is All You Need" and paper.authors == ["Ashish Vaswani"]
    arxiv = item("arxiv:1706.03762v5", provider="arxiv", kind=SourceKind.PREPRINT, arxiv_id="1706.03762", title=paper.title)
    assert is_same_work(paper, arxiv)  # One paper, found twice, is counted once.
    model = models[0]
    assert model.kind == SourceKind.IMPLEMENTATION and not model.is_academic and model.engagement["downloads"] == 27
    assert "fill-mask" in model.abstract and "arxiv:" not in model.abstract


def test_the_new_sources_are_registered_with_configurable_wikis():
    registry_ = default_registry(Settings(mediawiki_api_url="https://en.wikiversity.org/w/api.php"))
    assert {"wikipedia", "mediawiki", "huggingface", "huggingface_models"} <= set(registry_.names())
    assert "Wikiversity" in registry_.get("mediawiki").description


def test_a_definition_question_searches_the_encyclopedia_first(tmp_path):
    kit = DiscoveryToolkit(Settings(output_dir=tmp_path, discovery_cache_hours=0))
    session = kit.session(ReActState(task="What is machine learning?", agent_name="t"))
    session.set_questions(LIVE_QUESTIONS)
    first = kit.planner.suggest(session, [1])[0]
    assert first.source == "wikipedia" and first.query == "machine learning"


def test_a_reference_work_yields_background_claims_from_its_opening(tmp_path):
    page = item("wiki:en.wikipedia.org:9", provider="wikipedia", kind=SourceKind.REFERENCE_WORK, title="Machine learning",
                authors=["Wikipedia contributors"],
                abstract=WIKI_RESPONSE["query"]["pages"][2]["extract"] + " It is used in many fields.")
    kit = toolkit(tmp_path, registry(wikipedia=returns(page)))
    state = ReActState(task="What is machine learning?", agent_name="t")
    run_tools(kit, state, ("discover", {"searches": [spec("wikipedia", "machine learning").model_dump()]}),
              ("extract_evidence", {"reference_ids": [page.reference_id]}))
    claims = kit.session(state).claims[page.reference_id]["claims"]
    assert claims[0]["claim"].startswith("Machine learning (ML) is a field") and claims[0]["kind"] == "background"


def test_a_provider_failure_while_judging_after_the_loop_keeps_the_evidence(tmp_path):
    """Live benchmark run: the loop stopped, then a DNS outage hit the evidence judge in build_brief, and the whole
    investigation was reported as failed. Offline fallback is disabled here, as in production."""
    def judge(schema, prompt):
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "direct", "questions": [1]}]}
        raise ProviderError("network", "gemini", "gemini-3.5-flash-lite", "ConnectError: getaddrinfo failed")

    def decide(prompt, step):
        if step == 1:
            return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}}
        return {"thought": "done", "final": {}}

    result, _ = run_agent(tmp_path, registry(openalex=returns(CAFFEINE)), decide, judge=judge, allow_offline_fallback=False)
    assert result.stop_reason == "provider_failure"
    assert result.discovery["provider_error"]["category"] == "network"
    assert result.discovery["decision"]["stop_cause"] == "model_failure"
    assert result.discovery["decision"]["state"] in ("blocked", "partially_complete")
    assert result.discovery["claims"]  # Read by rule from the found paper, kept although no model judged it.
    assert all(not c["answers"] for c in result.discovery["claims"])  # Unjudged evidence answers nothing.


def test_proxy_studies_neither_answer_nor_contest_a_yes_no_topic(tmp_path):
    """Live benchmark: beer-fermentation and biogas sound studies made "Does whale song improve sourdough rising?"
    contested. Studies of another product or setting are partial at most."""
    task = "Does listening to whale song improve sourdough rising?"
    beer = item("doi:10.1/a", title="Sound and beer fermentation", authors=["Ann A"],
                abstract="Sixty batches were tested in a randomized study. Results showed sound stimulation increased beer fermentation speed by 12%.")
    gas = item("doi:10.1/b", title="Acoustic stimulation of digesters", authors=["Bob B"],
               abstract="Twelve digesters were tested in a controlled study. Results showed sound had no effect on biogas production versus control.")

    def judge(schema, prompt):
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "partial"}, {"result": 2, "fit": "partial"}]}
        if schema is EvidenceReview:
            rows = re.findall(r"^(C\d+) \[source: .*?\] (.*)$", prompt, re.M)
            return {"claims": [{"claim": c, "topic": "against" if "no effect" in t else "for", "answers": [1]} for c, t in rows],
                    "relations": []}
        if schema is FocusVerdict:
            if "exactly this subject" in prompt:
                names = re.findall(r"^(C\d+) ", prompt.split("CLAIMS:")[1], re.M)
                return {"partial": names, "reasons": {n: "about another product, not sourdough" for n in names}}
            return {"helpful": []}
        return {}

    def decide(prompt, step):
        if step == 1:
            return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex", "sound fermentation").model_dump()]}}
        if step == 2:
            return {"thought": "s", "action": "extract_evidence", "arguments": {"reference_ids": ["doi:10.1/a", "doi:10.1/b"]}}
        return {"thought": "done", "final": {}}

    result, _ = run_agent(tmp_path, registry(openalex=returns(beer, gas)), decide, task=task, judge=judge)
    d = result.discovery
    assert not d["completion"]["criteria"]["topic_answered"] and not d["completion"]["conflicts"]
    assert d["decision"]["state"] == "insufficient_evidence"
    topic = [a for c in d["claims"] for a in c["assessments"] if a["question"] == 0]
    assert topic and all(a["relevance"] == "partial" and "another product" in a["reason"] for a in topic)
