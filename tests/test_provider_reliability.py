"""Provider reliability and the 23 Dec 2026 investigation failure ("Does social media negatively affect teen mental health?").

Root causes covered here:
- Gemini sometimes refused calls with HTTP 400 "User location is not supported"; the run then read as weak evidence.
- The judge's review named claims by the whole listing line ("C1 [source: ...] ..."), so every verdict was dropped.
- The planner read "social" in "social media" as "social context" and made the core questions optional.
Nothing here touches the network: HTTP is a MockTransport and model answers are scripted.
"""

import asyncio
import json
from unittest.mock import AsyncMock, PropertyMock, patch

import httpx
import pytest
from pydantic import BaseModel

from app.agent.discovery.judge import ClaimVerdict, EvidenceJudge, EvidenceReview, FocusVerdict, claim_id
from app.agent.discovery.models import ResearchQuestion
from app.agent.discovery.outcome import PENDING_STATES, ResearchController
from app.agent.discovery.planning import question_kind, validate_plan
from app.agent.discovery.sources import SourcePacer, SourceRegistry, default_registry
from app.agent.llm import PROVIDER_HEALTH, LLMClient, LLMFailureError, ProviderError
from app.config import Settings
from tests.test_research_intelligence import ALL, claim, report
from tests.test_research_studio import AUTH, studio, wait  # noqa: F401 - studio is a fixture

TEEN = "Does social media negatively affect teen mental health?"
LOCATION = {"error": {"code": 400, "message": "User location is not supported for the API use.", "status": "FAILED_PRECONDITION"}}


class Out(BaseModel):
    title: str


@pytest.fixture(autouse=True)
def fresh_health():
    PROVIDER_HEALTH.reset()
    yield
    PROVIDER_HEALTH.reset()


def settings(**extra) -> Settings:
    base = dict(llm_provider="gemini", gemini_api_key="g-key", openai_api_key=None, allow_offline_fallback=False)
    return Settings(**{**base, **extra})


def with_groq(**extra) -> Settings:
    return settings(llm_fallback_providers="groq,openrouter", groq_api_key="q-key", **extra)


def ok(content: str | None = '{"title": "Hi"}', reason: str = "stop") -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": reason}]})


def call(routes: dict[str, list[httpx.Response]], s: Settings, schema=Out, preprocess=None, client: LLMClient | None = None):
    """One complete_json call; ``routes`` maps a host to its canned responses. Returns (result, requests, sleeps)."""
    requests: list[httpx.Request] = []
    queues = {host: iter(rs) for host, rs in routes.items()}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return next(queues[request.url.host])

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sleep = AsyncMock()
    llm = client or LLMClient(s)
    with patch.object(LLMClient, "_openai_client", return_value=http), patch("app.agent.llm.asyncio.sleep", sleep):
        try:
            result = asyncio.run(llm.complete_json(schema, "sys", "user", max_tokens=500, preprocess=preprocess))
        except Exception as exc:  # noqa: BLE001 - returned for assertions
            result = exc
    return result, requests, [c.args[0] for c in sleep.await_args_list]


GOOGLE, GROQ, OPENROUTER = "generativelanguage.googleapis.com", "api.groq.com", "openrouter.ai"
MISTRAL = "api.mistral.ai"


def test_mistral_as_main_provider_sends_a_json_mode_request_with_its_own_key_and_model():
    s = Settings(llm_provider="mistral", mistral_api_key="m-key", gemini_api_key=None, allow_offline_fallback=False)
    assert s.active_llm_provider == "mistral" and s.active_llm_model == "mistral-small-latest"
    result, requests, _ = call({MISTRAL: [ok()]}, s)
    assert result == Out(title="Hi") and len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer m-key"
    body = json.loads(request.content)
    assert body["model"] == "mistral-small-latest" and body["response_format"] == {"type": "json_object"}


def test_mistral_takes_over_when_gemini_refuses_the_location_and_needs_a_key():
    s = settings(llm_fallback_providers="mistral,groq", mistral_api_key="m-key")
    result, requests, _ = call({GOOGLE: [httpx.Response(400, json=LOCATION)], MISTRAL: [ok()]}, s)
    assert result == Out(title="Hi") and [r.url.host for r in requests] == [GOOGLE, MISTRAL]
    assert settings(llm_fallback_providers="mistral").llm_provider_chain == ["gemini"]  # No key: skipped.
    assert Settings(llm_provider="mistral", mistral_api_key=None).active_llm_provider is None


def test_an_account_without_a_plan_moves_on_at_once():
    """Live (23 Dec 2026): Mistral answered HTTP 402 billing_no_api_budget_configured before a plan was chosen."""
    no_plan = httpx.Response(402, json={"message": "You need a subscription to access this API.",
                                        "type": "billing_no_api_budget_configured"})
    s = Settings(llm_provider="mistral", mistral_api_key="m", groq_api_key="q", llm_fallback_providers="groq",
                 gemini_api_key=None, allow_offline_fallback=False)
    result, requests, sleeps = call({MISTRAL: [no_plan], GROQ: [ok()]}, s)
    assert result == Out(title="Hi") and [r.url.host for r in requests] == [MISTRAL, GROQ] and sleeps == []


# --------------------------------------------------------------------------- 1. location refusal
def test_location_refusal_is_classified_and_never_retried():
    result, requests, sleeps = call({GOOGLE: [httpx.Response(400, json=LOCATION)]}, settings())
    assert isinstance(result, ProviderError)
    assert result.category == "location_unsupported" and result.status == 400
    assert len(requests) == 1 and sleeps == []  # A 400 is not retried at the same provider.
    assert result.failover and not result.retryable


def test_a_cut_off_json_answer_is_retried_with_more_room_then_succeeds():
    """Live (23 Dec 2026): Groq rejected gpt-oss answers cut off by reasoning with HTTP 400 json_validate_failed, and
    every benchmark run stopped because that read as an invalid request."""
    cut = httpx.Response(400, json={"error": {"message": "Failed to validate JSON.", "code": "json_validate_failed"}})
    s = Settings(llm_provider="groq", groq_api_key="q", allow_offline_fallback=False)
    result, requests, _ = call({GROQ: [cut, ok()]}, s)
    assert result == Out(title="Hi") and len(requests) == 2
    first, second = (json.loads(r.content)["max_tokens"] for r in requests)
    assert second == first * 2


def test_groq_headroom_never_pushes_a_request_past_the_per_minute_window():
    s = Settings(llm_provider="groq", groq_api_key="q", allow_offline_fallback=False)
    requests: list[httpx.Request] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: requests.append(r) or ok()))
    with patch.object(LLMClient, "_openai_client", return_value=http):
        asyncio.run(LLMClient(s).complete_json(Out, "sys", "x" * 18000, max_tokens=2500))  # ~6,000 prompt tokens
    sent = json.loads(requests[0].content)["max_tokens"]
    assert 2500 <= sent and 6000 + sent <= 8000 + 2500  # Never less than asked; headroom shrinks with the prompt.


def test_other_400s_stay_invalid_request_and_never_move_to_another_provider():
    bad = httpx.Response(400, json={"error": {"message": "Invalid JSON payload", "status": "INVALID_ARGUMENT"}})
    result, requests, _ = call({GOOGLE: [bad], GROQ: [ok()]}, with_groq())
    assert isinstance(result, ProviderError) and result.category == "invalid_request"
    assert [r.url.host for r in requests] == [GOOGLE]  # A malformed request would fail at every provider.


# --------------------------------------------------------------------------- 7. alternative provider
def test_location_refusal_moves_the_call_to_the_next_eligible_provider():
    llm = LLMClient(with_groq())
    result, requests, _ = call({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, with_groq(), client=llm)
    assert result == Out(title="Hi")
    assert [r.url.host for r in requests] == [GOOGLE, GROQ]
    assert (llm.last_provider, llm.last_model) == ("groq", "openai/gpt-oss-120b")
    groq = json.loads(requests[1].content)
    assert requests[1].headers["authorization"] == "Bearer q-key"
    assert groq["model"] == "openai/gpt-oss-120b" and groq["reasoning_effort"] == "medium"
    assert groq["max_tokens"] == 1500  # Room for gpt-oss's reasoning, inside Groq's 8K tokens-per-minute window.
    assert "response_format" not in groq  # Groq rejects a cut-off JSON answer outright; our parser and repair check it.
    health = PROVIDER_HEALTH.snapshot()
    assert health["gemini"]["last_error"]["category"] == "location_unsupported"
    assert health["gemini"]["cooling_down_seconds"] > 0 and health["groq"]["consecutive_failures"] == 0


def test_a_provider_that_just_failed_is_tried_last_not_dropped():
    call({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, with_groq())
    assert LLMClient(with_groq()).providers == ["groq", "gemini"]
    # Groq now fails too: Gemini is still tried, as the last resort.
    result, requests, _ = call({GROQ: [httpx.Response(429, text="Requests per day exceeded PerDay")], GOOGLE: [ok()]}, with_groq())
    assert result == Out(title="Hi") and [r.url.host for r in requests] == [GROQ, GOOGLE]


def test_fallbacks_without_a_key_are_ignored_and_offline_means_no_model():
    s = settings(llm_fallback_providers="groq, openrouter")  # No fallback keys.
    assert s.llm_provider_chain == ["gemini"]
    assert Settings(llm_provider="offline", gemini_api_key="g", groq_api_key="q", llm_fallback_providers="groq").llm_provider_chain == []
    assert Settings(llm_provider="groq", groq_api_key="q", gemini_api_key=None).llm_provider_chain == ["groq"]


# --------------------------------------------------------------------------- 2-5. transient failures
def test_temporary_503_is_retried_then_moves_on_when_it_persists():
    busy = [httpx.Response(503, json={"error": {"message": "overloaded"}})] * 5
    result, requests, sleeps = call({GOOGLE: busy, GROQ: [ok()]}, with_groq())
    assert result == Out(title="Hi")
    assert [r.url.host for r in requests].count(GOOGLE) == 5 and requests[-1].url.host == GROQ
    assert len(sleeps) == 4  # Bounded retries at Gemini before failing over.


def test_rate_limit_waits_and_a_spent_daily_quota_moves_on_at_once():
    minute = httpx.Response(429, json={"error": {"details": [{"retryDelay": "7s"}]}}, text=None)
    result, _, sleeps = call({GOOGLE: [minute, ok()]}, settings())
    assert result == Out(title="Hi") and sleeps and sleeps[0] >= 7
    daily = httpx.Response(429, text='{"error": {"message": "GenerateRequestsPerDay quota"}}')
    result, requests, sleeps = call({GOOGLE: [daily], GROQ: [ok()]}, with_groq())
    assert result == Out(title="Hi") and sleeps == [] and [r.url.host for r in requests] == [GOOGLE, GROQ]


def test_request_too_large_for_a_free_tier_moves_to_the_next_provider():
    result, requests, _ = call({GROQ: [httpx.Response(413, json={"error": {"message": "Request too large"}})],
                                OPENROUTER: [ok()]},
                               Settings(llm_provider="groq", groq_api_key="q", openrouter_api_key="o",
                                        llm_fallback_providers="openrouter", allow_offline_fallback=False))
    assert result == Out(title="Hi") and [r.url.host for r in requests] == [GROQ, OPENROUTER]


def test_empty_answers_are_retried_and_then_the_next_provider_answers():
    empty = [ok(content=None, reason="stop")] * 5
    result, requests, _ = call({GOOGLE: empty, GROQ: [ok()]}, with_groq())
    assert result == Out(title="Hi") and requests[-1].url.host == GROQ


def test_malformed_json_gets_one_repair_from_the_same_provider():
    result, requests, _ = call({GOOGLE: [ok("not json at all"), ok()]}, settings())
    assert result == Out(title="Hi") and [r.url.host for r in requests] == [GOOGLE, GOOGLE]
    assert "failed schema validation" in json.loads(requests[1].content)["messages"][1]["content"]


def test_all_providers_failing_names_every_one():
    result, _, _ = call({GOOGLE: [httpx.Response(400, json=LOCATION)],
                         GROQ: [httpx.Response(429, text="PerDay")]}, with_groq())
    assert isinstance(result, ProviderError)
    assert "gemini location_unsupported" in result.provider_message and "groq quota_exhausted" in result.provider_message


# --------------------------------------------------------------------------- 8. no provider
def test_no_provider_raises_instead_of_using_templates():
    s = Settings(llm_provider="gemini", gemini_api_key=None, allow_offline_fallback=False)
    with pytest.raises(LLMFailureError, match="No LLM provider"):
        LLMClient(s).available  # noqa: B018 - the property raises


# --------------------------------------------------------------------------- 6, 11. evidence judge
REVIEW_ECHO = {  # The shape Gemini returned on 23 Dec 2026: whole listing lines instead of "C1".
    "claims": [
        {"claim": "C1 [source: A Review of Anxiety and Depr] Conclusion: social media dependence is strongly associated with "
                  "the worsening of depression and anxiety", "topic": "for", "answers": [1, 3]},
        {"claim": "C2 [source: The Anxious Generation] ... is a 2024 book by Jonathan Haidt.", "topic": "none", "answers": []},
    ],
    "relations": [{"a": "C1 [source: x] y", "b": "C3 [source: z] w", "relation": "supports", "point": "Both tie heavy use to depression."}],
}


def judge_inputs():
    questions = [ResearchQuestion(text="What is the relationship between social media use and teen mental health?"),
                 ResearchQuestion(text="What limits the evidence?", perspective="critical"),
                 ResearchQuestion(text="What does empirical research say about the negative effects?")]
    claims = {"W1#1": {"claim": "Conclusion: social media dependence is strongly associated with the worsening of depression and anxiety"},
              "wiki#1": {"claim": "The Anxious Generation is a 2024 book by Jonathan Haidt."},
              "W2#1": {"claim": "Spending more than two hours a day correlates with increased depressive symptoms."}}
    return questions, claims, {"W1": "A Review", "wiki": "The Anxious Generation", "W2": "Exploring the Relationship"}


def test_claim_ids_are_read_from_the_start_of_whatever_the_model_wrote():
    assert claim_id("C12 [source: x] text") == "C12" and claim_id(' "C3" ') == "C3" and claim_id("[C4] t") == "C4"
    assert claim_id("no id here") == "no id here"
    assert ClaimVerdict(claim="C2 [source: s] t").claim == "C2"
    assert FocusVerdict(helpful=["C1 [x]"], reasons={"C1 [x] y": "r"}).model_dump() == {"helpful": ["C1"], "partial": [], "reasons": {"C1": "r"}}


def test_an_echoed_review_still_maps_claims_to_questions():
    """Before the fix every verdict here was dropped, and the topic read as unanswered."""
    questions, claims, titles = judge_inputs()
    judge = EvidenceJudge(settings())
    with patch.object(LLMClient, "_call_openai", AsyncMock(return_value=json.dumps(REVIEW_ECHO))):
        review = asyncio.run(judge.review(TEEN, questions, claims, titles))
    by = {v.claim: v for v in review.claims}
    assert set(by["W1#1"].answers) == {0, 1, 3}  # "for" also answers the topic itself.
    assert by["wiki#1"].answers == []
    assert [(r.a, r.b) for r in review.relations] == [("W1#1", "W2#1")]


def test_a_review_naming_none_of_the_claims_is_repaired_not_read_as_no_evidence():
    questions, claims, titles = judge_inputs()
    wrong = json.dumps({"claims": [{"claim": "Claim one", "topic": "for", "answers": [1]}]})
    right = json.dumps({"claims": [{"claim": "C1", "topic": "for", "answers": [1]}]})
    calls = AsyncMock(side_effect=[wrong, right])
    with patch.object(LLMClient, "_call_openai", calls):
        review = asyncio.run(EvidenceJudge(settings()).review(TEEN, questions, claims, titles))
    assert calls.await_count == 2 and "named none of the listed claims" in calls.await_args_list[1].args[1]
    assert review.claims[0].claim == "W1#1"


def test_a_judge_provider_failure_raises_and_is_never_a_verdict():
    questions, claims, titles = judge_inputs()
    refused = ProviderError("location_unsupported", "gemini", "gemini-3.5-flash-lite", "User location is not supported", 400)
    with patch.object(LLMClient, "_call_openai", AsyncMock(side_effect=refused)):
        with pytest.raises(ProviderError) as info:
            asyncio.run(EvidenceJudge(settings()).review(TEEN, questions, claims, titles))
    assert info.value.category == "location_unsupported" and "evidence judge" in info.value.provider_message


# --------------------------------------------------------------------------- planner: subject words
def test_words_of_the_subject_do_not_make_core_questions_optional():
    qs = [ResearchQuestion(text="What is the relationship between social media use and teen mental health?"),
          ResearchQuestion(text="What are the underlying mechanisms through which social media impacts adolescent well-being?"),
          ResearchQuestion(text="What does empirical research say about the negative effects of social media on teens?"),
          ResearchQuestion(text="What are the limitations and confounding factors in this literature?", perspective="critical"),
          ResearchQuestion(text="How does it shape public attitudes toward teens?", perspective="human")]
    plan = validate_plan(TEEN, qs)
    assert [q.required for q in plan.questions] == [True, True, True, True, False]
    assert plan.questions[4].kind == "context"  # A real social-context question stays optional.
    # Unchanged when the cue word is not part of the subject:
    assert question_kind(ResearchQuestion(text="What is the social impact of CRISPR?"), "Does CRISPR cure disease?") == "context"


# --------------------------------------------------------------------------- 10, 14. final state, evidence kept
def test_a_judge_failure_is_pending_evaluation_not_insufficient_evidence():
    r = report(status="continue", criteria={k: False for k in ALL},
               claims=[claim("W1#1", []), claim("W2#1", [])])
    decision = ResearchController.decide(r, "provider_failure")
    assert decision.state == "pending_evaluation" and decision.state in PENDING_STATES
    assert decision.stop_cause == "model_failure"
    assert not any(x.startswith("criterion not met") for x in decision.reasons)
    assert "not verified (evaluation did not finish): topic_answered" in decision.reasons


def test_a_finished_run_with_no_answering_claim_is_still_insufficient_evidence():
    r = report(status="saturated", criteria={**ALL, "topic_answered": False}, claims=[claim("W1#1", [1])])
    assert ResearchController.decide(r, "final_answer").state == "insufficient_evidence"


def test_independent_confirmation_is_still_required_for_complete():
    one_team = report(status="continue", criteria={**ALL, "independent_evidence": False, "cross_checked": False},
                      claims=[claim("W1#1", [0, 1])])
    assert ResearchController.decide(one_team, "final_answer").state != "complete"


# --------------------------------------------------------------------------- pipeline gate
def test_the_pipeline_stops_before_the_script_when_evaluation_did_not_finish(tmp_path):
    from app.schemas import ResearchResponse
    from app.services.orchestrator import ContentOrchestrator
    from tests.test_research_studio import contradiction_registry, follow_the_gaps, run

    research, _, _ = run(tmp_path / "r", contradiction_registry(), follow_the_gaps({"suggested_hook": "Is coffee faster?"}))
    stopped = ResearchResponse.model_validate({
        **research.model_dump(), "stop_reason": "provider_failure",
        "discovery": {**(research.discovery or {}), "provider_error": {"provider": "gemini", "category": "location_unsupported"}},
    })
    orch = ContentOrchestrator(Settings(output_dir=tmp_path / "out", anthropic_api_key="t"))
    script = AsyncMock()
    with patch.object(orch.researcher, "run", AsyncMock(return_value=stopped)), patch.object(orch.scriptwriter, "write", script):
        with pytest.raises(LLMFailureError, match="pending evaluation"):
            asyncio.run(orch.run(TEEN, produce_media=False, use_feedback=False))
    script.assert_not_awaited()


# --------------------------------------------------------------------------- 9. recovery
def test_a_stopped_investigation_resumes_as_a_linked_follow_up(studio):  # noqa: F811
    client, _, output = studio
    run_id = client.post("/api/v1/investigations", headers=AUTH, json={"subject": TEEN}).json()["run_id"]
    wait(client, run_id)
    assert client.post(f"/api/v1/investigations/{run_id}/resume", headers=AUTH).status_code == 409  # Finished normally.

    manifest = output / run_id / "investigation.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps({**data, "research_state": "pending_evaluation", "stop_cause": "model_failure"}), encoding="utf-8")
    before = manifest.read_text(encoding="utf-8")
    no_model = client.post(f"/api/v1/investigations/{run_id}/resume", headers=AUTH)
    assert no_model.status_code == 503 and no_model.json()["error"]["code"] == "no_provider"

    with patch.object(LLMClient, "providers", new_callable=PropertyMock, return_value=["groq"]):
        resumed = client.post(f"/api/v1/investigations/{run_id}/resume", headers=AUTH)
    assert resumed.status_code == 202
    child = resumed.json()
    assert child["parent_run_id"] == run_id and child["follow_up_kind"] == "resume_after_provider_failure"
    assert child["subject"] == TEEN
    wait(client, child["run_id"])
    assert manifest.read_text(encoding="utf-8") == before  # The stopped run and its evidence are never changed.


# --------------------------------------------------------------------------- shared source infrastructure
def test_registry_subset_keeps_named_sources_and_rejects_typos():
    full = default_registry(Settings())
    assert full.subset(["openalex", "arxiv"]).names() == ["openalex", "arxiv"]
    with pytest.raises(ValueError, match="Unknown discovery source"):
        full.subset(["openalx"])
    assert isinstance(full.subset([]), SourceRegistry)


def test_source_pacing_is_shared_across_workers():
    pacer = SourcePacer()
    waits = [pacer.reserve("arxiv", 3.0) for _ in range(3)]
    assert waits[0] == 0 and waits[1] == pytest.approx(3.0, abs=0.05) and waits[2] == pytest.approx(6.0, abs=0.05)
    assert pacer.reserve("openalex", 1.0) == 0  # Each API has its own gap.


# --------------------------------------------------------------------------- summary-only failure
def test_a_refusal_while_wording_the_summary_keeps_the_research_verdict(tmp_path):
    """Live run, 23 Dec 2026: all five criteria held and the completion check accepted the research; then Gemini refused
    the location while the summary was being worded, and the whole investigation read as "pending evaluation"."""
    from app.agent.discovery.judge import ScreenResponse
    from app.agent.discovery.synthesis import SynthesisDraft
    from tests.test_discovery import item, registry, returns, run_agent, spec

    caffeine = item("doi:10.1/a")

    def judge(schema, prompt):
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "direct", "questions": [1]}]}
        if schema is EvidenceReview:
            return {"claims": [{"claim": "C1", "topic": "for", "answers": [1]}], "relations": []}
        if schema is FocusVerdict:
            return {"helpful": [], "partial": []}
        if schema is SynthesisDraft:
            raise ProviderError("location_unsupported", "gemini", "gemini-3.5-flash-lite", "User location is not supported", 400)
        raise AssertionError(schema)

    def decide(prompt, step):
        if step == 1:
            return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}}
        if step == 2:
            return {"thought": "read", "action": "extract_evidence", "arguments": {"reference_ids": [caffeine.reference_id]}}
        return {"thought": "done", "final": {}}

    result, _ = run_agent(tmp_path, registry(openalex=returns(caffeine)), decide, judge=judge, allow_offline_fallback=False)
    d = result.discovery
    assert result.stop_reason != "provider_failure" and d["provider_error"] is None
    assert d["synthesis_error"]["category"] == "location_unsupported"
    assert d["synthesis"]["written_by"] == "evidence_only"  # The verified claims' own words; no model involved.
    assert d["decision"]["stop_cause"] != "model_failure" and d["decision"]["state"] not in PENDING_STATES
    assert any("Summary wording unavailable (gemini location_unsupported)" in r for r in d["decision"]["reasons"])
    assert any(c["answers"] for c in d["claims"])  # The judge's verdicts were kept.



def test_a_request_over_the_per_minute_cap_moves_on_without_waiting():
    too_big = httpx.Response(429, json={"error": {"message": "Request too large for model `qwen/qwen3.8-27b` ... "
                                                              "output tokens per minute (OTPM): Limit 1000, Requested 1782."}})
    s = Settings(llm_provider="groq", groq_api_key="q", llm_fallback_providers="gemini", gemini_api_key="g",
                 allow_offline_fallback=False)
    result, requests, sleeps = call({GROQ: [too_big], GOOGLE: [ok()]}, s)
    assert result == Out(title="Hi") and len(requests) == 2 and not sleeps
