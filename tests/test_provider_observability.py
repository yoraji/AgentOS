"""Every model call is traceable to the provider that actually answered it.

Background (23 Dec 2026): runs with ``LLM_FALLBACK_PROVIDERS=groq`` "succeeded" after Gemini location refusals, but no
record said whether Gemini or Groq had answered. ``ProviderLedger`` records what happened, never what was configured.
Nothing here touches the network: HTTP is a MockTransport, and the investigation test fakes the layer below recording.
"""

import asyncio
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest

from app.agent import research_agent
from app.agent.discovery import benchmark
from app.agent.discovery.judge import EvidenceReview, FocusVerdict, ScreenResponse
from app.agent.discovery.models import DiscoveryReport
from app.agent.llm import PROVIDER_HEALTH, LLMClient, ProviderError, ProviderLedger, record_provider_calls
from app.agent.research_agent import ResearchAgent
from app.config import Settings
from app.schemas import ResearchResponse
from tests.test_provider_reliability import GOOGLE, GROQ, LOCATION, Out, call, ok, settings, with_groq
from tests.test_research_benchmark import FAKE_KEY, FakeAgent, pinned_gemini  # noqa: F401 - pinned_gemini is a fixture

QUOTA = httpx.Response(402, json={"message": "You need a subscription", "type": "billing_no_api_budget_configured"})


@pytest.fixture(autouse=True)
def fresh_health():
    PROVIDER_HEALTH.reset()
    yield
    PROVIDER_HEALTH.reset()


def recorded(routes, s, ledger: ProviderLedger | None = None):
    with record_provider_calls(ledger) as ledger:
        result, requests, _ = call(routes, s)
    return result, requests, ledger


# --------------------------------------------------------------------------- 1. Gemini succeeds
def test_a_gemini_answer_is_recorded_with_its_http_attempts_and_latency():
    busy = httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
    result, requests, ledger = recorded({GOOGLE: [busy, ok()]}, with_groq())
    assert result == Out(title="Hi") and len(requests) == 2
    [c] = ledger.calls
    assert c["requested_provider"] == "gemini" and c["answered_by"] == "gemini"
    assert c["model"] == "gemini-3.5-flash-lite" and c["ok"] and not c["failover"] and c["error_category"] is None
    assert c["attempts"] == 2 and c["latency_ms"] >= 0 and c["schema"] == "Out"
    s = ledger.summary()
    assert s["total_requests"] == 1 and s["failovers"] == 0 and s["answered_by"] == {"gemini": 1}
    assert s["by_provider"]["gemini"] == {**s["by_provider"]["gemini"], "requests": 1, "succeeded": 1, "failed": 0,
                                          "http_attempts": 2}


# --------------------------------------------------------------------------- 2 + 4. failover
def test_gemini_refuses_and_groq_answers_and_groq_is_recorded_as_the_answer():
    result, requests, ledger = recorded({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, with_groq())
    assert result == Out(title="Hi") and [r.url.host for r in requests] == [GOOGLE, GROQ]
    [c] = ledger.calls
    assert c["requested_provider"] == "gemini" and c["answered_by"] == "groq" and c["model"] == "openai/gpt-oss-120b"
    assert c["ok"] and c["failover"] and c["error_category"] is None and c["attempts"] == 2
    assert [(r["provider"], r["ok"], r["error_category"], r["status"]) for r in c["requests"]] == [
        ("gemini", False, "location_unsupported", 400), ("groq", True, None, None)]
    s = ledger.summary()
    assert s["failovers"] == 1 and s["calls_answered_after_failover"] == 1 and s["answered_by"] == {"groq": 1}
    assert s["by_provider"]["gemini"]["failed"] == 1 and s["by_provider"]["gemini"]["succeeded"] == 0
    assert s["by_provider"]["gemini"]["error_categories"] == {"location_unsupported": 1}
    assert s["by_provider"]["groq"]["succeeded"] == 1


def test_while_gemini_cools_down_the_next_call_is_credited_to_groq_not_to_the_configured_gemini():
    s = with_groq()
    ledger = ProviderLedger()
    recorded({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, s, ledger)
    _, requests, _ = recorded({GROQ: [ok()]}, s, ledger)  # Gemini is cooling down: Groq goes first.
    assert [r.url.host for r in requests] == [GROQ]
    second = ledger.calls[1]
    assert second["requested_provider"] == "gemini" and second["answered_by"] == "groq" and not second["failover"]
    assert ledger.summary()["answered_by"] == {"groq": 2} and [c["call"] for c in ledger.calls] == [1, 2]


# --------------------------------------------------------------------------- 3. both fail
def test_when_every_provider_fails_the_call_is_recorded_as_failed_with_each_request():
    result, requests, ledger = recorded({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [QUOTA]}, with_groq())
    assert isinstance(result, ProviderError) and [r.url.host for r in requests] == [GOOGLE, GROQ]
    [c] = ledger.calls
    assert not c["ok"] and c["answered_by"] is None and c["failover"] and c["error_category"] == "quota_exhausted"
    assert c["model"] == "openai/gpt-oss-120b"  # The last provider tried.
    s = ledger.summary()
    assert s["failed_calls"] == 1 and s["succeeded_calls"] == 0 and s["answered_by"] == {}
    assert {p: (r["succeeded"], r["failed"]) for p, r in s["by_provider"].items()} == {"gemini": (0, 1), "groq": (0, 1)}


def test_an_answer_that_fails_validation_is_a_failed_call_not_a_failover():
    bad = ok('{"nope": 1}')
    with record_provider_calls() as ledger:
        result, requests, _ = call({GOOGLE: [bad, bad]}, with_groq())
    assert isinstance(result, ValueError) and len(requests) == 2  # The usual one repair retry, nothing more.
    [c] = ledger.calls
    assert not c["ok"] and not c["failover"] and c["error_category"] == "invalid_output" and c["attempts"] == 2


def test_recording_changes_nothing_and_records_nothing_without_a_ledger():
    routes = {GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}
    plain, plain_requests, _ = call(routes, with_groq())
    PROVIDER_HEALTH.reset()
    watched, watched_requests, ledger = recorded(routes, with_groq())
    assert plain == watched and [r.url.host for r in plain_requests] == [r.url.host for r in watched_requests]
    assert len(ledger.calls) == 1


def test_a_nested_ledger_also_reports_to_the_enclosing_one():
    with record_provider_calls() as outer:
        call({GOOGLE: [ok()]}, settings())
        with record_provider_calls() as inner:
            call({GOOGLE: [ok()]}, settings())
    assert len(inner.calls) == 1 and len(outer.calls) == 2 and [c["call"] for c in outer.calls] == [1, 2]


def test_no_key_or_header_value_is_recorded():
    _, _, ledger = recorded({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, with_groq())
    text = json.dumps(ledger.report())
    assert "g-key" not in text and "q-key" not in text and "Bearer" not in text


# --------------------------------------------------------------------------- 5. one investigation, many calls
def test_every_call_of_an_investigation_is_credited_to_the_provider_that_answered(tmp_path):
    """The real agent and the real failover; only the request itself is faked, per provider."""
    from app.agent.react.state import ReActDecision
    from tests.test_discovery import item, registry, returns, spec

    caffeine = item("doi:10.1/a")
    truth: list[tuple[str, str]] = []

    def answer(schema, step):
        if schema is ReActDecision:
            if step == 1:
                return {"thought": "s", "action": "discover", "arguments": {"searches": [spec("openalex").model_dump()]}}
            if step == 2:
                return {"thought": "read", "action": "extract_evidence",
                        "arguments": {"reference_ids": [caffeine.reference_id]}}
            return {"thought": "done", "final": {}}
        if schema is ScreenResponse:
            return {"results": [{"result": 1, "fit": "direct", "questions": [1]}]}
        if schema is EvidenceReview:
            return {"claims": [{"claim": "C1", "topic": "for", "answers": [1]}], "relations": []}
        if schema is FocusVerdict:
            return {"helpful": [], "partial": []}
        return {}

    async def complete_with(self, provider, schema, system, user, temperature, max_tokens, preprocess):
        if provider == "gemini" and schema is EvidenceReview:
            raise ProviderError("location_unsupported", "gemini", "gemini-3.5-flash-lite", "User location is not supported", 400)
        truth.append((schema.__name__, provider))
        steps = sum(name == "ReActDecision" for name, _ in truth)
        return schema.model_validate(answer(schema, steps))

    events: list[tuple[str, dict]] = []
    s = Settings(llm_provider="gemini", gemini_api_key="g-key", llm_fallback_providers="groq", groq_api_key="q-key",
                 openai_api_key=None, anthropic_api_key=None, output_dir=tmp_path, discovery_cache_hours=0)
    agent = ResearchAgent(s)
    agent.discovery.registry = agent.discovery.executor.registry = agent.discovery.planner.registry = registry(
        openalex=returns(caffeine))
    original = LLMClient._complete_with
    LLMClient._complete_with = complete_with
    try:
        result = asyncio.run(agent.run("Does caffeine improve reaction time?", max_iterations=6,
                                       on_event=lambda t, d: events.append((t, d))))
    finally:
        LLMClient._complete_with = original

    usage = result.provider_usage
    calls = usage["calls"]
    assert len(calls) == len(truth) > 3
    assert Counter((c["schema"], c["answered_by"]) for c in calls) == Counter(truth)
    assert {c["requested_provider"] for c in calls} == {"gemini"}
    review = [c for c in calls if c["schema"] == "EvidenceReview"]
    assert review and review[0]["answered_by"] == "groq" and review[0]["failover"]
    assert any(c["schema"] == "ReActDecision" and c["answered_by"] == "gemini" for c in calls)
    summary = usage["summary"]
    assert summary["logical_calls"] == len(truth) and sum(summary["answered_by"].values()) == len(truth)
    assert summary["failovers"] == 1 and summary["by_provider"]["gemini"]["failed"] == 1
    # The same usage is in the saved report and in the event the Control Center stores, also for a failed run.
    assert result.discovery["provider_usage"] == usage
    assert DiscoveryReport.model_validate(result.discovery).provider_usage == usage
    assert [d for t, d in events if t == "research.provider_usage"][0]["summary"] == summary


def test_a_failed_investigation_still_emits_its_provider_usage(tmp_path):
    events: list[tuple[str, dict]] = []

    async def complete_with(self, provider, schema, *args):
        raise ProviderError("location_unsupported", provider, "m", "User location is not supported", 400)

    s = Settings(llm_provider="gemini", gemini_api_key="g-key", llm_fallback_providers="", openai_api_key=None,
                 anthropic_api_key=None, output_dir=tmp_path, discovery_cache_hours=0, allow_offline_fallback=False)
    original = LLMClient._complete_with
    LLMClient._complete_with = complete_with
    try:
        with pytest.raises(Exception):
            asyncio.run(ResearchAgent(s).run("Does caffeine improve reaction time?", max_iterations=3,
                                             on_event=lambda t, d: events.append((t, d))))
    finally:
        LLMClient._complete_with = original
    [usage] = [d for t, d in events if t == "research.provider_usage"]
    assert usage["summary"]["failed_calls"] >= 1 and usage["summary"]["answered_by"] == {}
    assert usage["calls"][0]["requests"][0]["error_category"] == "location_unsupported"


# --------------------------------------------------------------------------- 6. benchmark isolation
def test_the_benchmark_preflight_never_falls_back_even_with_groq_configured(pinned_gemini):
    s = benchmark.benchmark_settings()
    assert s.llm_provider_chain == ["gemini"]
    with record_provider_calls() as ledger:
        result, requests, _ = call({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, s)
    assert isinstance(result, ProviderError) and result.category == "location_unsupported"
    assert [r.url.host for r in requests] == [GOOGLE]  # Groq is never asked.
    assert set(ledger.summary()["by_provider"]) == {"gemini"} and ledger.calls[0]["attempts"] == 1


def test_benchmark_records_carry_provider_identity_and_a_foreign_provider_stops_the_benchmark(
        pinned_gemini, monkeypatch, tmp_path):
    async def gemini_answers(self, system, user, temperature, max_tokens, provider="openai"):
        return '{"ok": true}'

    monkeypatch.setattr(LLMClient, "_call_openai", gemini_answers)
    monkeypatch.setattr(research_agent, "ResearchAgent", FakeAgent)
    run_dir = asyncio.run(benchmark.run_benchmark(["llm"], repeats=2, out_root=tmp_path))
    records = [json.loads(x) for x in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    for r in records:
        assert r["provider_usage"]["summary"]["answered_by"] == {"gemini": 1}
        assert {c["requested_provider"] for c in r["provider_usage"]["calls"]} == {"gemini"}
    assert FAKE_KEY not in (run_dir / "records.jsonl").read_text(encoding="utf-8")

    # If a request ever reached another provider, the remaining runs are skipped and the reason says so.
    class SwitchingAgent(FakeAgent):
        async def run(self, question, max_iterations=8):
            leaked = self.settings.model_copy(update={"llm_provider": "groq"})
            await LLMClient(leaked).complete_json(benchmark.PreflightReply, "s", "u")
            return await super().run(question, max_iterations)

    monkeypatch.setattr(research_agent, "ResearchAgent", SwitchingAgent)
    run_dir = asyncio.run(benchmark.run_benchmark(["llm"], repeats=3, out_root=tmp_path))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "stopped" and "groq" in manifest["stopped_reason"] and manifest["runs"] == 1


# --------------------------------------------------------------------------- 7. historical reports
def test_reports_and_records_saved_before_provider_recording_still_load():
    from tests.test_content_quality import _brief
    from tests.test_research_intelligence import solid

    old_report = solid().model_dump(mode="json")
    del old_report["provider_usage"]  # As written before this field existed.
    assert DiscoveryReport.model_validate(old_report).provider_usage is None
    old_response = ResearchResponse(brief=_brief(), stop_reason="final_answer", iterations=1).model_dump(mode="json")
    del old_response["provider_usage"]
    assert ResearchResponse.model_validate(old_response).provider_usage is None
    record = benchmark.RunRecord.model_validate({
        "case": "llm", "repeat": 1, "started_at": "2026-12-23T00:00:00+00:00", "elapsed_s": 1.0,
        "score": {"key": "llm", "question": "q", "research_state": None, "stop_cause": None, "passed": False,
                  "checks": {}, "failures": [], "measures": {}},
        "calls": {}})
    assert record.provider_usage is None


def test_every_saved_investigation_and_benchmark_report_on_disk_still_loads():
    """Real files from earlier runs, if this checkout has any (output/ is not in git). Read only."""
    root = Path(__file__).resolve().parents[1] / "output"
    paths = [*root.glob("*/discovery_report.json"), *root.glob("benchmark/*-report.json"),
             *root.glob("benchmark/runs/*/reports/*.json")]
    if not paths:
        pytest.skip("no saved reports in this checkout")
    for path in paths:
        DiscoveryReport.model_validate(json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- final verification
# Per call: the responses Gemini gives, whether Groq is needed, and what must be recorded.
SCRIPTS = [
    ("ok", ["ok"], False, "gemini", 1),
    ("busy-then-ok", ["503", "ok"], False, "gemini", 2),
    ("refused", ["location"], True, "groq", 2),
    ("busy-twice", ["503", "503", "ok"], False, "gemini", 3),
]


def _response(kind: str) -> httpx.Response:
    if kind == "ok":
        return ok()
    if kind == "503":
        return httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
    return httpx.Response(400, json=LOCATION)


@pytest.mark.parametrize("seed", range(10))
def test_concurrent_calls_are_each_credited_with_their_own_provider_and_attempts(seed, monkeypatch):
    """Twelve calls in flight at once, answers arriving in a random order: no call takes another's attempts or answer."""
    import random

    from pydantic import create_model

    rng = random.Random(seed)
    queues: dict[tuple[str, str], list[httpx.Response]] = {}
    for i in range(12):
        name, gemini, needs_groq, _, _ = SCRIPTS[i % 4]
        queues[(f"call-{i}", GOOGLE)] = [_response(k) for k in gemini]
        if needs_groq:
            queues[(f"call-{i}", GROQ)] = [ok()]

    async def handler(request: httpx.Request) -> httpx.Response:
        user = json.loads(request.content)["messages"][1]["content"]
        await asyncio.sleep(rng.uniform(0, 0.02))  # Answers come back interleaved.
        return queues[(user, request.url.host)].pop(0)

    monkeypatch.setattr("app.agent.llm._retry_delay", lambda *a, **k: 0.001)
    schemas = [create_model(f"Call{i}", title=(str, ...)) for i in range(12)]

    async def main():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(LLMClient, "_openai_client", lambda self: http)
        llm = LLMClient(with_groq())  # One client shared by every call, as in the judge.
        return await asyncio.gather(*(llm.complete_json(schemas[i], "sys", f"call-{i}", max_tokens=50)
                                      for i in range(12)))

    with record_provider_calls() as ledger:
        results = asyncio.run(main())
    assert all(r.title == "Hi" for r in results)
    by_schema = {c["schema"]: c for c in ledger.calls}
    assert len(by_schema) == 12
    for i in range(12):
        name, _, needs_groq, answered, attempts = SCRIPTS[i % 4]
        c = by_schema[f"Call{i}"]
        assert (c["answered_by"], c["attempts"], c["failover"]) == (answered, attempts, needs_groq), (seed, name, c)
        assert [r["provider"] for r in c["requests"]] == (["gemini", "groq"] if needs_groq else ["gemini"])
    assert ledger.summary()["failovers"] == 3 and ledger.summary()["answered_by"] == {"gemini": 9, "groq": 3}


def test_sibling_investigations_keep_separate_ledgers_and_a_closed_ledger_records_nothing_more():
    async def investigation(label: str, n: int, s: Settings) -> ProviderLedger:
        with record_provider_calls() as ledger:
            for _ in range(n):
                await LLMClient(s).complete_json(Out, "sys", label, max_tokens=50)
                await asyncio.sleep(0)  # Let the sibling interleave.
        return ledger

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.001)
        return ok()

    async def main(s: Settings):
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch_client(http):
            with record_provider_calls() as outer:
                a, b = await asyncio.gather(investigation("a", 3, s), investigation("b", 5, s))
            await LLMClient(s).complete_json(Out, "sys", "after", max_tokens=50)  # Outside every block.
        return outer, a, b

    outer, a, b = asyncio.run(main(settings()))
    assert len(a.calls) == 3 and len(b.calls) == 5 and len(outer.calls) == 8
    assert [c["call"] for c in a.calls] == [1, 2, 3] and [c["call"] for c in outer.calls] == list(range(1, 9))
    # Records are copies: changing one ledger's record never changes the enclosing ledger's.
    a.calls[0]["requests"][0]["provider"] = "changed"
    a.report()["calls"][1]["requests"][0]["provider"] = "changed"
    assert all(r["provider"] == "gemini" for c in outer.calls for r in c["requests"])
    assert a.calls[1]["requests"][0]["provider"] == "gemini"


def patch_client(http):
    from unittest.mock import patch

    return patch.object(LLMClient, "_openai_client", return_value=http)


def test_a_cooldown_skip_a_failover_and_a_direct_answer_read_differently():
    """Cooldown: requested != answered, one request, no failover. Failover: the refused request is listed first."""
    s, ledger = with_groq(), ProviderLedger()
    recorded({GOOGLE: [ok()]}, s, ledger)
    recorded({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, s, ledger)
    recorded({GROQ: [ok()]}, s, ledger)
    direct, failover, skipped = ledger.calls
    shape = lambda c: (c["requested_provider"], c["answered_by"], c["failover"], [r["provider"] for r in c["requests"]])  # noqa: E731
    assert shape(direct) == ("gemini", "gemini", False, ["gemini"])
    assert shape(failover) == ("gemini", "groq", True, ["gemini", "groq"])
    assert shape(skipped) == ("gemini", "groq", False, ["groq"])  # Gemini was never asked: it was cooling down.


def test_the_usage_event_stays_small_and_passes_the_control_center_redaction_intact():
    from app.control_center.security import redact_sensitive

    ledger = ProviderLedger()
    for _ in range(40):  # The benchmark's upper estimate for one investigation.
        recorded({GOOGLE: [httpx.Response(400, json=LOCATION)], GROQ: [ok()]}, with_groq(), ledger)
        PROVIDER_HEALTH.reset()
    usage = ledger.report()
    size = len(json.dumps(usage))
    assert size < 40_000, size
    assert redact_sensitive(usage) == usage  # Nothing redacted, truncated or cut at 40 calls.
