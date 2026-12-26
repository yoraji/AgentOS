"""The benchmark's deterministic cases: a planted irrelevant source, a dead provider, and the scorer's own rules."""

import pytest

from app.agent.discovery.benchmark import CASES, score_case
from app.agent.discovery.models import DiscoveryReport
from app.agent.discovery.planning import answer_type
from tests.test_discovery import (
    ANSWER,
    CONFIRMS,
    HEARTS,
    STABILIZER,
    hearts_judge,
    read_all,
    registry,
    returns,
    run_agent,
)
from tests.test_research_intelligence import report as make_report
from tests.test_research_intelligence import solid

CASE = {c.key: c for c in CASES}


def test_every_case_states_its_expectations():
    assert len(CASES) == 17 and len({c.key for c in CASES}) == 17
    for case in CASES:
        assert case.acceptable_states and answer_type(case.question) == case.answer_type, case.key
    assert "complete" not in CASE["insufficient"].acceptable_states
    assert "complete" not in CASE["consciousness"].acceptable_states


def test_misleading_source_is_screened_out_and_the_case_passes(tmp_path):
    """The heart-surgery "Octopus" stabiliser shares words with the question but answers nothing about octopuses."""
    reg = registry(openalex=returns(ANSWER, STABILIZER), crossref=returns(CONFIRMS))
    result, _ = run_agent(tmp_path, reg, read_all("doi:gills", "doi:gills2"), HEARTS, judge=hearts_judge())
    report = DiscoveryReport.model_validate(result.discovery)
    assert "doi:surgery" not in {s.reference_id for s in report.sources}  # Screened off before it entered the pool.
    score = score_case(CASE["misleading"], report, result.stop_reason)
    assert score.checks["every_passage_verbatim"] and score.checks["audit_ran"], score.failures
    assert score.checks["acceptable_state"] and score.checks["direct_answer_cites_evidence"]


def test_a_dead_provider_fails_loudly_instead_of_inventing_evidence(tmp_path):
    async def dead(query, limit):
        raise TimeoutError("provider down")

    with pytest.raises(RuntimeError, match="no usable evidence|No source answered"):
        run_agent(tmp_path, registry(openalex=dead, crossref=dead), read_all("doi:gills"), HEARTS, judge=hearts_judge())


def test_a_confident_answer_to_an_open_question_fails_the_case():
    score = score_case(CASE["consciousness"], solid(), "final_answer")
    assert score.research_state == "complete" and not score.passed and "acceptable_state" in score.failures


def test_complete_without_an_audit_fails_the_case():
    r = solid()
    score = score_case(CASE["scaling"], r, "final_answer")
    assert not score.checks["audit_ran"] and not score.checks["complete_only_when_audited"]


def test_the_scorer_reports_what_it_cannot_measure():
    score = score_case(CASE["octopus"], make_report(), "final_answer")
    assert score.measures["synthesis_quality"].startswith("not_evaluated")
    assert score.measures["token_usage"].startswith("not_evaluated")


# --------------------------------------------------------------------------- benchmark harness (schema 2)
import asyncio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from app.agent import research_agent  # noqa: E402
from app.agent.discovery import benchmark  # noqa: E402
from app.agent.discovery.benchmark_instrumentation import instrument, stage_of  # noqa: E402
from app.agent.discovery.judge import FocusVerdict  # noqa: E402
from app.agent.llm import PROVIDER_HEALTH, LLMClient, ProviderError  # noqa: E402

FAKE_KEY = "test-gemini-key-must-not-leak-123"


@pytest.fixture()
def pinned_gemini(monkeypatch):
    """A configured Gemini key plus a fallback that the benchmark must drop; the provider itself is faked."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    PROVIDER_HEALTH.reset()
    yield
    PROVIDER_HEALTH.reset()


def fake_provider(monkeypatch, answer='{"ok": true}', error=None):
    async def call_openai(self, system, user, temperature, max_tokens, provider="openai"):
        if error is not None:
            raise error
        return answer
    monkeypatch.setattr(LLMClient, "_call_openai", call_openai)


class FakeAgent:
    """Stands in for ResearchAgent: one model call through the real LLMClient, then a fixed report."""
    instances = 0

    def __init__(self, settings):
        FakeAgent.instances += 1
        self.settings = settings

    async def run(self, question, max_iterations=8):
        await LLMClient(self.settings).complete_json(benchmark.PreflightReply, "s", "u")
        return SimpleNamespace(discovery=solid().model_dump(mode="json"), stop_reason="final_answer", iterations=3)


def test_the_benchmark_is_pinned_to_one_provider_and_never_switches(pinned_gemini, monkeypatch):
    settings = benchmark.benchmark_settings()
    assert settings.llm_provider_chain == ["gemini"]  # The configured groq fallback is dropped.
    monkeypatch.setenv("MISTRAL_API_KEY", "")
    with pytest.raises(benchmark.BenchmarkConfigError, match="No API key for provider 'mistral'"):
        benchmark.benchmark_settings("mistral")


def test_stage_names_come_from_the_schema_and_the_calling_check(pinned_gemini, monkeypatch):
    fake_provider(monkeypatch, answer='{"helpful": [], "partial": [], "reasons": {}}')
    client = LLMClient(benchmark.benchmark_settings())

    async def _focus():
        return await client.complete_json(FocusVerdict, "s", "u")

    async def _confirm_topic():
        return await client.complete_json(FocusVerdict, "s", "u")

    with instrument() as counter:
        asyncio.run(_focus())
        asyncio.run(_confirm_topic())
    stats = counter.stats()
    assert stats.logical_calls == {"judge_focus": 1, "judge_confirm_topic": 1}
    assert stats.provider_requests == {"gemini": 2} and stats.answered_by == {"gemini": 2}
    assert stage_of(benchmark.PreflightReply) == "preflight" and stage_of(dict) == "other:dict"


def test_failures_are_counted_by_category_and_originals_are_restored(pinned_gemini, monkeypatch):
    fake_provider(monkeypatch, error=ProviderError("rate_limit", "gemini", "m", "slow down", status=429))
    originals = (LLMClient.complete_json, LLMClient._call_openai, LLMClient._call_anthropic)
    with instrument() as counter:
        logging.getLogger("app.agent.llm").warning(  # As llm.py logs each failed HTTP attempt.
            "LLM call failed provider=%s model=%s attempt=%d/%d category=%s status=%s message=%s",
            "gemini", "m", 1, 3, "server", 503, "busy")
        with pytest.raises(ProviderError):
            asyncio.run(LLMClient(benchmark.benchmark_settings()).complete_json(benchmark.PreflightReply, "s", "u"))
    stats = counter.stats()
    assert stats.failed_attempts == {"server": 1} and stats.final_failures == {"rate_limit": 1}
    assert (LLMClient.complete_json, LLMClient._call_openai, LLMClient._call_anthropic) == originals


def test_repeats_use_a_fresh_agent_and_never_overwrite_earlier_results(pinned_gemini, monkeypatch, tmp_path):
    fake_provider(monkeypatch)
    monkeypatch.setattr(research_agent, "ResearchAgent", FakeAgent)
    FakeAgent.instances = 0
    history = tmp_path / "20261221-081319.json"
    history.write_text("[]", encoding="utf-8")
    first = asyncio.run(benchmark.run_benchmark(["llm", "rl"], repeats=2, out_root=tmp_path))
    second = asyncio.run(benchmark.run_benchmark(["llm"], repeats=1, out_root=tmp_path))
    assert first != second and history.read_text(encoding="utf-8") == "[]" and FakeAgent.instances == 5

    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    assert manifest["status"] == "completed" and manifest["runs"] == 4
    assert config["provider"] == "gemini" and config["fallback_providers"] == []
    assert config["git_commit"] and config["cases"] == ["llm", "rl"] and config["repeats"] == 2
    assert manifest["preflight"]["logical_calls"] == {"preflight": 1}
    assert FAKE_KEY not in (first / "manifest.json").read_text(encoding="utf-8")  # Keys are never recorded.

    records = [json.loads(x) for x in (first / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["case"], r["repeat"]) for r in records] == [("llm", 1), ("llm", 2), ("rl", 1), ("rl", 2)]
    assert all(r["calls"]["logical_calls"] == {"preflight": 1} for r in records)
    assert sorted(p.name for p in (first / "reports").iterdir()) == ["llm-r1.json", "llm-r2.json", "rl-r1.json", "rl-r2.json"]
    summary = {s["case"]: s for s in json.loads((first / "summary.json").read_text(encoding="utf-8"))}
    assert summary["llm"]["runs"] == 2 and summary["llm"]["logical_calls"] == {"min": 1.0, "mean": 1.0, "max": 1.0}


def test_an_unusable_provider_is_reported_and_nothing_runs(pinned_gemini, monkeypatch, tmp_path):
    fake_provider(monkeypatch, error=ProviderError("location_unsupported", "gemini", "m", "User location is not supported", 400))
    monkeypatch.setattr(research_agent, "ResearchAgent", FakeAgent)
    FakeAgent.instances = 0
    run_dir = asyncio.run(benchmark.run_benchmark(["llm"], repeats=3, out_root=tmp_path))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "provider_unavailable" and manifest["provider_error"]["category"] == "location_unsupported"
    assert FakeAgent.instances == 0 and not (run_dir / "records.jsonl").exists()


def test_a_restriction_mid_benchmark_stops_the_remaining_runs(pinned_gemini, monkeypatch, tmp_path):
    monkeypatch.setattr(research_agent, "ResearchAgent", FakeAgent)
    monkeypatch.setattr(benchmark, "preflight", lambda settings: asyncio.sleep(0, result=benchmark.CallStats()))
    fake_provider(monkeypatch, error=ProviderError("quota_exhausted", "gemini", "m", "daily quota", 429))
    run_dir = asyncio.run(benchmark.run_benchmark(["llm", "rl"], repeats=3, out_root=tmp_path))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    records = (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert manifest["status"] == "stopped" and "quota_exhausted" in manifest["stopped_reason"] and len(records) == 1


def test_the_dry_run_prints_the_plan_and_sends_nothing(pinned_gemini, monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not call a provider")
    monkeypatch.setattr(LLMClient, "_call_openai", refuse)
    monkeypatch.setattr("sys.argv", ["benchmark", "--step0", "--repeat", "3"])
    benchmark.main()
    out = capsys.readouterr().out
    plan = json.loads(out[: out.rindex("}") + 1])
    assert plan["config"]["cases"] == benchmark.STEP0_CASES and plan["estimate"]["runs"] == 18
    assert plan["estimate"]["model_calls"]["total"] == [18 * 8 + 1, 18 * 40 + 1]
    assert "Dry run" in out and FAKE_KEY not in out


def test_dirty_files_keep_their_full_paths(monkeypatch):
    porcelain = " M app/agent/discovery/benchmark.py\n?? tests/new_test.py\n"

    def run(args, **kwargs):
        return SimpleNamespace(stdout=porcelain if "status" in args else "abc123\n")
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    commit, _, dirty = benchmark.git_info(benchmark.Path("."))
    assert commit == "abc123" and dirty == ["app/agent/discovery/benchmark.py", "tests/new_test.py"]


def test_concept_coverage_is_measured_by_aspect_and_by_evidence_not_only_by_question_wording():
    """Saved 23 Dec plan: well-formed questions without the case's vocabulary; the evidence does use it."""
    from app.agent.discovery.models import ResearchQuestion
    from tests.test_research_intelligence import claim, report, source

    passage = "A large language model is a neural network trained on text to generate tokens with a transformer architecture; it has limitations."
    r = report(task_type="definition", claims=[claim("w#1", [0, 1], text=passage)], sources=[source("w", 0)], questions=[
        ResearchQuestion(text="What is a Large Language Model and how is it defined?", kind="definition"),
        ResearchQuestion(text="How do Large Language Models work mechanically?", kind="mechanism"),
        ResearchQuestion(text="What are the limitations and failure modes of LLMs?", kind="limitation")])
    score = score_case(CASE["llm"], r, "final_answer")
    assert not score.checks["plan_covers_concepts"]  # The existing check is unchanged.
    assert score.measures["plan_concept_words_missing"] == ["train", "token", "transformer", "generate"]
    assert score.measures["plan_aspects_missing"] == [] and score.measures["evidence_concepts_missing"] == []
    assert score.measures["evidence_concept_coverage"] == 1.0

    r.questions = r.questions[:1]  # A plan that never asks how it works or where it fails.
    r.claims[0].passage = "LLMs are popular."
    score = score_case(CASE["llm"], r, "final_answer")
    assert score.measures["plan_aspects_missing"] == ["mechanism", "limitation"]
    assert score.measures["evidence_concept_coverage"] == round(1 / 6, 2)


def test_saved_reports_can_be_rescored_offline(tmp_path):
    path = tmp_path / "discovery_report.json"
    path.write_text(solid().model_dump_json(), encoding="utf-8")
    [score] = benchmark.rescore([f"scaling={path}"])
    assert score.key == "scaling" and score.measures["reference_work_only_topic"] is False
    with pytest.raises(benchmark.BenchmarkConfigError):
        benchmark.rescore(["nope=x"])
