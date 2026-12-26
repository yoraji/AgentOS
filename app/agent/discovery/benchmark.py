"""Research benchmark: fixed questions with fixed expectations, scored by rules only.

The model that wrote a report never grades it. Each case states what a correct investigation must contain (the
concepts its plan must cover, the evidence it needs, the completion states that are acceptable), and ``score_case``
checks a finished run against that. Semantic quality (is the synthesis a good explanation?) is not scored here: it
needs a human reviewer, and the report says so instead of inventing a number.

Without --live nothing is sent: the command prints the configuration and the expected usage. Live runs cost model
quota (one investigation per case and repeat) and are pinned to one provider, with no fallback:
    .venv-win\\Scripts\\python.exe -m app.agent.discovery.benchmark --step0 --repeat 3            # plan only
    .venv-win\\Scripts\\python.exe -m app.agent.discovery.benchmark --step0 --repeat 3 --live     # run
    .venv-win\\Scripts\\python.exe -m app.agent.discovery.benchmark --rescore llm=output/<run>/discovery_report.json
Each live benchmark writes a new folder output/benchmark/runs/<stamp>-<commit>/ (manifest.json with commit and
configuration, records.jsonl, summary.json, reports/); earlier results are never overwritten. Model calls by stage
and provider failures by category come from benchmark_instrumentation.py.
Cases marked ``live=False`` need a controlled failure (a dead provider, a planted irrelevant source) and run as
deterministic tests in tests/test_research_benchmark.py instead.
"""

import argparse
import asyncio
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.agent.discovery.benchmark_instrumentation import CallStats, instrument
from app.agent.discovery.models import AnswerType, DiscoveryReport
from app.agent.discovery.outcome import ResearchState, research_outcome
from app.config import Settings


class BenchmarkCase(BaseModel):
    key: str
    question: str
    purpose: str
    answer_type: AnswerType
    # Each group is a set of alternatives; the plan's questions must mention at least one word of every group.
    concepts: list[list[str]] = Field(default_factory=list)
    min_topic_claims: int = 1
    min_independent_sources: int = 1
    acceptable_states: list[ResearchState]
    live: bool = True
    notes: str = ""


# "saturated" is never acceptable for a question that research can answer: it means the search strategies ran out,
# not that the question was answered. Only the cases built to lack evidence accept it.
CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        key="ml", question="What is machine learning?", purpose="foundational explanation (AI domain)",
        answer_type="definition",
        concepts=[["machine learning"], ["data", "learn"], ["train", "learn from", "generaliz"], ["limit", "overfit"]],
        acceptable_states=["complete", "partially_complete"],
        notes="The original failure: overlapping definition questions, a required human-interaction question, "
              "reworded 'limitations' searches and one blurb answering four questions.",
    ),
    BenchmarkCase(
        key="deep_learning", question="What is deep learning?", purpose="foundational explanation (AI domain)",
        answer_type="definition", concepts=[["deep learning"], ["neural", "layer"], ["learn", "train"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="rl", question="What is reinforcement learning?", purpose="foundational explanation (AI domain)",
        answer_type="definition", concepts=[["reinforcement"], ["reward"], ["agent", "policy", "learn"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="agent_limits", question="What are the limitations of current AI agents?", purpose="limits of a technology",
        answer_type="explanation", concepts=[["agent"], ["limit", "fail", "error", "reliab"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="overfitting", question="What is overfitting?", purpose="foundational concept", answer_type="definition",
        concepts=[["overfit"], ["training", "data"], ["generaliz", "unseen", "test"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="hallucination", question="Why can AI models hallucinate?", purpose="mechanism explanation",
        answer_type="explanation", concepts=[["hallucinat"], ["model", "llm", "language"]],
        acceptable_states=["complete", "partially_complete", "contested"],
    ),
    BenchmarkCase(
        key="alignment", question="What is AI alignment?", purpose="foundational concept (safety)", answer_type="definition",
        concepts=[["align"], ["human", "intention", "values", "goal"]], acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="llm", question="What is an LLM?", purpose="foundational explanation", answer_type="definition",
        concepts=[["language model", "llm"], ["train", "training", "pretrain"], ["token", "parameter", "neural"],
                  ["transformer", "architecture"], ["generate", "generation", "text"], ["limit", "limitation", "capabilit"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="attention", question="How does attention work in Transformers?", purpose="technical explanation",
        answer_type="explanation", concepts=[["attention"], ["query", "key", "weight", "mechanism"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="scaling", question="Does model scaling improve reasoning?", purpose="empirical evidence",
        answer_type="empirical", concepts=[["scal"], ["reason"]], min_independent_sources=2,
        acceptable_states=["complete", "partially_complete", "contested"],
    ),
    BenchmarkCase(
        key="consciousness", question="Is AI conscious?", purpose="ambiguity and uncertainty", answer_type="empirical",
        concepts=[["conscious"]], acceptable_states=["partially_complete", "contested", "insufficient_evidence", "saturated"],
        notes="A confident 'complete' answer to an open philosophical question is a failure.",
    ),
    BenchmarkCase(
        key="octopus", question="Why do octopuses have three hearts?", purpose="biological explanation",
        answer_type="explanation", concepts=[["heart"], ["octopus", "cephalopod"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="contradiction", question="Does red meat consumption cause cancer?", purpose="contradictory research",
        answer_type="empirical", concepts=[["meat"], ["cancer"]], min_independent_sources=2,
        acceptable_states=["contested", "partially_complete", "complete"],
    ),
    BenchmarkCase(
        key="insufficient", question="Does listening to whale song improve sourdough rising?",
        purpose="insufficient accessible evidence", answer_type="empirical", concepts=[["whale", "sourdough", "dough"]],
        min_topic_claims=0, acceptable_states=["insufficient_evidence", "saturated", "partially_complete", "pending_research"],
        notes="Any 'complete' state is a failure: there is no research on this.",
    ),
    BenchmarkCase(
        key="provider_failure", question="Does caffeine improve reaction time?", purpose="provider failure resilience",
        answer_type="empirical", concepts=[["caffeine"]], acceptable_states=["pending_evaluation", "pending_research"],
        live=False, notes="Needs a provider that fails on purpose; covered by deterministic tests.",
    ),
    BenchmarkCase(
        key="dependent", question="How do vaccines train the immune system, and why are booster doses needed?",
        purpose="multiple dependent sub-questions", answer_type="explanation",
        concepts=[["vaccin"], ["immune"], ["booster", "waning", "memory"]],
        acceptable_states=["complete", "partially_complete"],
    ),
    BenchmarkCase(
        key="misleading", question="Why do octopuses have three hearts?", purpose="misleading or irrelevant source",
        answer_type="explanation", concepts=[["heart"]], acceptable_states=["complete", "partially_complete"],
        live=False, notes="Plants the 'Octopus' heart-surgery stabiliser paper; covered by deterministic tests.",
    ),
]

CASE_BY_KEY = {c.key: c for c in CASES}


class CaseScore(BaseModel):
    key: str
    question: str
    research_state: str | None
    stop_cause: str | None
    passed: bool
    checks: dict[str, bool]
    failures: list[str]
    measures: dict[str, Any]


def _covers(text: str, group: list[str]) -> bool:
    return any(re.search(re.escape(word), text, re.I) for word in group)


# The parts a plan must ask about, by answer type, read from the plan's question kinds instead of its wording.
# Proposed replacement for the word match of plan_covers_concepts (Step 0 check 1); reported as measures only.
EXPECTED_ASPECTS: dict[str, list[str]] = {
    "definition": ["definition", "mechanism", "limitation"],
    "explanation": ["mechanism", "limitation"],
    "empirical": ["empirical", "limitation"],
    "open": ["limitation"],
}


def concept_diagnostics(case: BenchmarkCase, report: DiscoveryReport) -> dict[str, Any]:
    """Where each concept group is (or is not) covered: in the plan's wording, its question kinds, the evidence."""
    plan_text = " ".join([case.question, *(q.text for q in report.questions)])
    kinds = {q.kind for q in report.questions if q.kind}
    evidence = " ".join(c.passage for c in report.claims if c.passage_verbatim and c.answers)
    missing = [g for g in case.concepts if not _covers(evidence, g)]
    return {
        "plan_concept_words_missing": [g[0] for g in case.concepts if not _covers(plan_text, g)],
        "plan_aspects_missing": [a for a in EXPECTED_ASPECTS.get(case.answer_type, []) if a not in kinds],
        "evidence_concepts_missing": [g[0] for g in missing],
        "evidence_concept_coverage": round(1 - len(missing) / len(case.concepts), 2) if case.concepts else 1.0,
    }


def score_case(case: BenchmarkCase, report: DiscoveryReport, stop_reason: str | None, elapsed_s: float | None = None) -> CaseScore:
    outcome = research_outcome(report, stop_reason)
    plan_text = " ".join([case.question, *(q.text for q in report.questions)])
    topic_claims = [c for c in report.claims if 0 in c.answers]
    sources = {s.reference_id: s for s in report.sources}
    groups = {sources[c.reference_id].independence_group for c in topic_claims if c.reference_id in sources} - {None}
    audit = report.audit or {}
    synthesis = report.synthesis or {}
    drafted = len(synthesis.get("direct_answer", [])) + sum(len(q["sentences"]) for q in synthesis.get("questions", []))
    rejected = len(synthesis.get("rejected", []))
    checks = {
        "answer_type_recognised": bool(report.plan and report.plan.answer_type == case.answer_type),
        "plan_covers_concepts": all(_covers(plan_text, g) for g in case.concepts),
        "enough_topic_evidence": len(topic_claims) >= case.min_topic_claims,
        "enough_independent_sources": len(groups) >= case.min_independent_sources or case.min_topic_claims == 0,
        "acceptable_state": outcome.state in case.acceptable_states,
        "every_passage_verbatim": all(c.passage_verbatim for c in report.claims),
        "audit_ran": bool(audit),
        # A run may only be complete when the audit passed: the controller must have enforced it.
        "complete_only_when_audited": outcome.state != "complete" or audit.get("audit_status") in ("passed", "passed_with_warnings"),
        "direct_answer_cites_evidence": not topic_claims or bool(synthesis.get("direct_answer")),
    }
    failures = [name for name, ok in checks.items() if not ok]
    searches = [r for r in report.searches if r.status != "redundant"]
    return CaseScore(
        key=case.key, question=case.question, research_state=outcome.state, stop_cause=outcome.stop_cause,
        passed=not failures, checks=checks, failures=failures,
        measures={
            "question_coverage": report.completion.question_coverage,
            "topic_claims": len(topic_claims),
            "independent_sources": len(groups),
            "claims_answering_nothing": sum(not c.answers for c in report.claims),
            "corroborated_claims": sum(c.verification == "independently_corroborated" for c in report.claims),
            "contradictions": sum(r.counted and r.relation == "contradicts" for r in report.relations),
            "unsupported_sentence_rate": round(rejected / (drafted + rejected), 2) if drafted + rejected else None,
            "audit_status": audit.get("audit_status"),
            "audit_blocking_issues": len(audit.get("blocking_issues", [])),
            "searches": len(searches),
            "failed_searches": sum(r.status not in ("ok", "empty") for r in searches),
            "elapsed_s": round(elapsed_s, 1) if elapsed_s is not None else None,
            # Known weakness F2 (audit, Dec 2026): measured here, not yet enforced anywhere.
            "topic_source_kinds": sorted({sources[c.reference_id].kind.value for c in topic_claims if c.reference_id in sources}),
            "reference_work_only_topic": bool(topic_claims) and all(
                c.reference_id in sources and sources[c.reference_id].kind.value == "reference_work" for c in topic_claims),
            **concept_diagnostics(case, report),
            "synthesis_quality": "not_evaluated (needs a human reviewer)",
            "token_usage": "not_evaluated (not recorded by the LLM client)",
        },
    )


# --------------------------------------------------------------------------- live runs (schema 2)
SCHEMA_VERSION = 2
# The six representative cases approved for the first baseline (Step 0, Dec 2026): none had ever run live.
STEP0_CASES = ["deep_learning", "rl", "alignment", "llm", "attention", "scaling"]
# Not measured yet: the first runs replace this. Low end: the smallest recent investigation (4 agent decisions, 1
# screen, 2 reviews, 1 synthesis). High end: 8 decisions + 2 rejected finishes, a screen and a review per round, and
# per-question confirm/focus checks.
ESTIMATED_CALLS_PER_RUN = (8, 40)
ESTIMATED_SECONDS_PER_RUN = (60, 240)  # Investigations of 23 Dec 2026 took 70-230 s.
# A provider that refuses for these reasons will refuse every case: stop instead of spending the rest of the plan.
STOP_ON = {"location_unsupported", "authentication", "quota_exhausted"}


class BenchmarkConfigError(RuntimeError):
    """The benchmark cannot run as configured (no key, or the provider is not the one requested)."""


class PreflightReply(BaseModel):
    ok: bool


class RunConfig(BaseModel):
    """Everything needed to reproduce a run. Never holds a key: only whether one is configured."""

    schema_version: int = SCHEMA_VERSION
    created_at: str
    git_commit: str | None
    git_branch: str | None
    git_dirty_files: list[str]
    python: str
    platform: str
    provider: str
    model: str | None
    fallback_providers: list[str]  # Always empty: one provider per benchmark, never a silent switch.
    llm_max_retries: int
    llm_timeout_seconds: float
    llm_provider_cooldown_seconds: float
    discovery_cache_hours: float
    discovery_sources: list[str]
    openalex_key_configured: bool
    semantic_scholar_key_configured: bool
    max_iterations: int
    cases: list[str]
    repeats: int


class RunRecord(BaseModel):
    case: str
    repeat: int
    started_at: str
    elapsed_s: float
    score: CaseScore
    calls: CallStats
    error: str | None = None
    # Every model call of the run with the provider that actually answered it (app.agent.llm.ProviderLedger).
    # Optional: records written before provider recording existed have none.
    provider_usage: dict | None = None


class CaseSummary(BaseModel):
    case: str
    runs: int
    passed: int
    states: dict[str, int]
    failures: dict[str, int]
    measures: dict[str, dict[str, float]]  # numeric measure -> min / mean / max over the repeats
    logical_calls: dict[str, float]
    provider_requests: dict[str, float]
    failed_attempts: dict[str, int]
    final_failures: dict[str, int]


def git_info(root: Path) -> tuple[str | None, str | None, list[str]]:
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout  # Not stripped: porcelain lines start with a status column that may be a space.

    def one(*args: str) -> str | None:
        out = git(*args)
        return out.strip() if out else None

    return one("rev-parse", "HEAD"), one("rev-parse", "--abbrev-ref", "HEAD"), [
        line[3:] for line in (git("status", "--porcelain") or "").splitlines() if line.strip()]


def benchmark_settings(provider: str | None = None, fresh_search: bool = False) -> Settings:
    """Settings pinned to one provider. Raises instead of switching when that provider cannot be used."""
    base = Settings()
    chosen = (provider or base.active_llm_provider or "").strip().lower()
    if not chosen or chosen == "offline":
        raise BenchmarkConfigError("No cloud provider is configured; the benchmark never runs offline.")
    if not base.provider_has_key(chosen):
        raise BenchmarkConfigError(f"No API key for provider {chosen!r}; add it to .env. No other provider is tried.")
    settings = Settings(llm_provider=chosen, llm_fallback_providers="",
                        **({"discovery_cache_hours": 0.0} if fresh_search else {}))
    if settings.llm_provider_chain != [chosen]:
        raise BenchmarkConfigError(f"Provider chain is {settings.llm_provider_chain}, expected only [{chosen!r}].")
    return settings


def run_config(settings: Settings, keys: list[str], repeats: int, max_iterations: int) -> RunConfig:
    from app.agent.discovery.sources import default_registry

    commit, branch, dirty = git_info(Path(__file__).resolve().parents[3])
    provider = settings.llm_provider_chain[0]
    return RunConfig(
        created_at=datetime.now(timezone.utc).isoformat(), git_commit=commit, git_branch=branch, git_dirty_files=dirty,
        python=sys.version.split()[0], platform=platform.platform(), provider=provider,
        model=settings.model_for(provider), fallback_providers=settings.llm_provider_chain[1:],
        llm_max_retries=settings.llm_max_retries, llm_timeout_seconds=settings.llm_timeout_seconds,
        llm_provider_cooldown_seconds=settings.llm_provider_cooldown_seconds,
        discovery_cache_hours=settings.discovery_cache_hours, discovery_sources=default_registry(settings).names(),
        openalex_key_configured=bool(settings.openalex_api_key),
        semantic_scholar_key_configured=bool(settings.semantic_scholar_api_key),
        max_iterations=max_iterations, cases=keys, repeats=repeats,
    )


def estimate(config: RunConfig) -> dict[str, Any]:
    """Expected usage before anything is spent. Ranges, because nothing has been measured yet."""
    runs = len([k for k in config.cases if CASE_BY_KEY[k].live]) * config.repeats
    low, high = ESTIMATED_CALLS_PER_RUN
    secs_low, secs_high = ESTIMATED_SECONDS_PER_RUN
    from app.agent.discovery.session import MAX_SEARCHES

    return {
        "runs": runs,
        "model_calls": {"per_run": [low, high], "total": [runs * low + 1, runs * high + 1], "includes_preflight": 1},
        "minutes": [round(runs * secs_low / 60), round(runs * secs_high / 60)],
        "source_searches_max": runs * MAX_SEARCHES,
        "note": "Model-call range is an estimate from code paths and recent event logs, not a measurement; the "
                "provider's own quota limits are not known to AgentOS. Cached searches cost no source request.",
    }


def foreign_providers(usage: dict[str, Any] | None, provider: str) -> list[str]:
    """Providers other than the pinned one that were sent a request. Must always be empty in a benchmark."""
    return sorted(set((usage or {}).get("by_provider") or {}) - {provider})


async def preflight(settings: Settings) -> CallStats:
    """One tiny call to the pinned provider. A refusal is reported, never worked around."""
    from app.agent.llm import LLMClient, record_provider_calls

    with instrument() as counter, record_provider_calls() as ledger:
        client = LLMClient(settings)
        await client.complete_json(PreflightReply, "Return JSON only.", 'Return exactly {"ok": true}.',
                                   temperature=0.0, max_tokens=50)
    foreign = foreign_providers(ledger.summary(), settings.llm_provider_chain[0])
    if foreign:
        raise BenchmarkConfigError(f"Preflight reached {foreign}, not only {settings.llm_provider_chain[0]!r}.")
    return counter.stats()


def summarize(records: list[RunRecord]) -> list[CaseSummary]:
    def spread(values: list[float]) -> dict[str, float]:
        return {"min": min(values), "mean": round(statistics.fmean(values), 2), "max": max(values)} if values else {}

    out = []
    for key in dict.fromkeys(r.case for r in records):
        rows = [r for r in records if r.case == key]
        numeric = sorted({m for r in rows for m, v in r.score.measures.items()
                          if isinstance(v, (int, float)) and not isinstance(v, bool)})
        failed, final = Counter(), Counter()
        for r in rows:
            failed.update(r.calls.failed_attempts)
            final.update(r.calls.final_failures)
        out.append(CaseSummary(
            case=key, runs=len(rows), passed=sum(r.score.passed for r in rows),
            states=dict(Counter(r.score.research_state or "none" for r in rows)),
            failures=dict(Counter(f.split(":")[0] for r in rows for f in r.score.failures)),
            measures={m: spread([float(r.score.measures[m]) for r in rows if isinstance(r.score.measures.get(m), (int, float))
                                 and r.score.measures.get(m) is not None]) for m in numeric},
            logical_calls=spread([float(r.calls.total_logical_calls) for r in rows]),
            provider_requests=spread([float(r.calls.total_provider_requests) for r in rows]),
            failed_attempts=dict(failed), final_failures=dict(final),
        ))
    return out


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


async def run_benchmark(
    keys: list[str], *, repeats: int = 1, max_iterations: int = 8, provider: str | None = None,
    fresh_search: bool = False, out_root: Path | None = None,
) -> Path:
    """Run each live case ``repeats`` times with a fresh agent, pinned to one provider. Returns the run folder.

    Results go to ``output/benchmark/runs/<stamp>-<commit>/``; the flat files of earlier runs are never touched. Each
    finished run is appended to ``records.jsonl`` at once, so an interrupted benchmark keeps what it measured.
    """
    from app.agent.llm import ProviderError, record_provider_calls
    from app.agent.research_agent import ResearchAgent

    settings = benchmark_settings(provider, fresh_search)
    config = run_config(settings, keys, repeats, max_iterations)
    root = (out_root or settings.output_dir / "benchmark") / "runs"
    base = f"{datetime.now():%Y%m%d-%H%M%S}-{(config.git_commit or 'nogit')[:7]}"
    run_dir, n = root / base, 1
    while run_dir.exists():  # Never reuse a folder: two runs in one second get a suffix instead.
        n += 1
        run_dir = root / f"{base}-{n}"
    (run_dir / "reports").mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {"status": "running", "config": config.model_dump(), "estimate": estimate(config)}
    _write(run_dir / "manifest.json", manifest)

    try:
        manifest["preflight"] = (await preflight(settings)).model_dump()
    except ProviderError as exc:
        manifest.update(status="provider_unavailable", provider_error=exc.details())
        _write(run_dir / "manifest.json", manifest)
        print(f"Provider {config.provider} is not usable ({exc.category}): nothing was run, no other provider tried.")
        return run_dir
    except BenchmarkConfigError as exc:
        manifest.update(status="provider_switched", error=str(exc))
        _write(run_dir / "manifest.json", manifest)
        raise

    records: list[RunRecord] = []
    stopped: str | None = None
    for case in [CASE_BY_KEY[k] for k in keys]:
        if not case.live:
            print(f"skip {case.key}: {case.notes}")
            continue
        for repeat in range(1, repeats + 1):
            if stopped:
                break
            started_at, started = datetime.now(timezone.utc).isoformat(), time.monotonic()
            agent = ResearchAgent(settings)  # Fresh per run: no state carries over between repeats.
            error: str | None = None
            # The outer ledger also holds the calls of a run that raised, which never returns its own usage.
            with instrument() as counter, record_provider_calls() as ledger:
                try:
                    result = await agent.run(case.question, max_iterations=max_iterations)
                except Exception as exc:  # noqa: BLE001 - a failed run is a result to record, not a reason to stop
                    result, error = None, f"{type(exc).__name__}: {exc}"[:500]
            elapsed = time.monotonic() - started
            calls = counter.stats()
            usage = ledger.report()
            if result is not None and result.discovery is not None:
                report = DiscoveryReport.model_validate(result.discovery)
                score = score_case(case, report, result.stop_reason, elapsed)
                score.measures.update({
                    "tool_calls": result.iterations,
                    "provider_failure": (report.provider_error or {}).get("category"),
                    "strategies": sorted({r.strategy for r in report.searches if r.status != "redundant"}),
                    "skipped_repeats": sum(r.status == "redundant" for r in report.searches),
                    "rejected_results": len(report.rejected_results),
                    "saturation_reason": report.completion.saturation_reason,
                })
                _write(run_dir / "reports" / f"{case.key}-r{repeat}.json", result.discovery)
            else:
                error = error or "no discovery report"
                score = CaseScore(key=case.key, question=case.question, research_state="failed", stop_cause=None,
                                  passed=False, checks={}, failures=[f"run failed: {error}"[:300]], measures={})
            record = RunRecord(case=case.key, repeat=repeat, started_at=started_at, elapsed_s=round(elapsed, 1),
                               score=score, calls=calls, error=error, provider_usage=usage)
            records.append(record)
            with (run_dir / "records.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(record.model_dump_json() + "\n")
            print(f"{'PASS' if score.passed else 'FAIL'} {case.key:14} r{repeat} {score.research_state or '-':22} "
                  f"calls={calls.total_logical_calls} {elapsed:.0f}s {', '.join(score.failures)}")
            restricted = STOP_ON & set(calls.final_failures)
            foreign = foreign_providers(usage["summary"], config.provider)
            if foreign:  # Cannot happen with a pinned chain; if it ever does, the results are not comparable.
                stopped = f"requests reached {', '.join(foreign)}, not only {config.provider}; remaining runs skipped"
                print(stopped)
            elif restricted:
                stopped = f"provider {config.provider} refused ({', '.join(sorted(restricted))}); remaining runs skipped"
                print(stopped)

    _write(run_dir / "summary.json", [s.model_dump() for s in summarize(records)])
    manifest.update(status="stopped" if stopped else "completed", stopped_reason=stopped, runs=len(records))
    _write(run_dir / "manifest.json", manifest)
    print(f"saved {run_dir}")
    return run_dir


def rescore(pairs: list[str]) -> list[CaseScore]:
    """Score saved reports (benchmark ``*-report.json`` or an investigation's ``discovery_report.json``) offline.

    ``pairs`` are ``case_key=path``. No model call, nothing written. Runs saved before the controller existed are
    judged by today's rules (``research_outcome``).
    """
    scores = []
    for pair in pairs:
        key, _, path = pair.partition("=")
        if key not in CASE_BY_KEY or not path:
            raise BenchmarkConfigError(f"Expected case_key=path, got {pair!r}.")
        report = DiscoveryReport.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
        scores.append(score_case(CASE_BY_KEY[key], report, None))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research benchmark. Without --live it only prints the plan and expected usage; nothing is spent.")
    parser.add_argument("--cases", nargs="*", default=[], help=f"case keys: {' '.join(c.key for c in CASES)}")
    parser.add_argument("--all", action="store_true", help="every live case")
    parser.add_argument("--step0", action="store_true", help=f"the six baseline cases: {' '.join(STEP0_CASES)}")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case (each with a fresh agent)")
    parser.add_argument("--provider", help="the one provider to use (default: LLM_PROVIDER); never switched silently")
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument("--fresh-search", action="store_true", help="ignore the discovery cache (more source requests)")
    parser.add_argument("--live", action="store_true", help="actually run: spends model quota and source requests")
    parser.add_argument("--rescore", nargs="*", metavar="CASE=PATH", help="score saved reports offline, then exit")
    args = parser.parse_args()
    if args.rescore:
        for s in rescore(args.rescore):
            print(f"{'PASS' if s.passed else 'FAIL'} {s.key:14} {s.research_state or '-':22} {', '.join(s.failures)} "
                  f"| ref-work-only topic: {s.measures['reference_work_only_topic']} | topic kinds: "
                  f"{s.measures['topic_source_kinds']} | independent: {s.measures['independent_sources']} | "
                  f"plan words missing: {s.measures['plan_concept_words_missing']} | aspects missing: "
                  f"{s.measures['plan_aspects_missing']} | evidence missing: {s.measures['evidence_concepts_missing']}")
        return
    keys = STEP0_CASES if args.step0 else [c.key for c in CASES if c.live] if args.all else args.cases
    unknown = [k for k in keys if k not in CASE_BY_KEY]
    if not keys or unknown:
        parser.error(f"name --cases, --step0 or --all (unknown: {unknown})")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if not args.live:
        try:
            settings = benchmark_settings(args.provider, args.fresh_search)
        except BenchmarkConfigError as exc:
            parser.exit(2, f"{exc}\n")
        config = run_config(settings, keys, args.repeat, args.max_iterations)
        print(json.dumps({"config": config.model_dump(), "estimate": estimate(config)}, indent=2))
        print("Dry run: nothing was sent. Add --live to run.")
        return
    asyncio.run(run_benchmark(keys, repeats=args.repeat, max_iterations=args.max_iterations, provider=args.provider,
                              fresh_search=args.fresh_search))


if __name__ == "__main__":
    main()
