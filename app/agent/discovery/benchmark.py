"""Research benchmark: fixed questions with fixed expectations, scored by rules only.

The model that wrote a report never grades it. Each case states what a correct investigation must contain (the
concepts its plan must cover, the evidence it needs, the completion states that are acceptable), and ``score_case``
checks a finished run against that. Semantic quality (is the synthesis a good explanation?) is not scored here: it
needs a human reviewer, and the report says so instead of inventing a number.

Live use costs model quota (one investigation per case):
    .venv-win\\Scripts\\python.exe -m app.agent.discovery.benchmark --cases llm octopus
    .venv-win\\Scripts\\python.exe -m app.agent.discovery.benchmark --all
Cases marked ``live=False`` need a controlled failure (a dead provider, a planted irrelevant source) and run as
deterministic tests in tests/test_research_benchmark.py instead.
"""

import argparse
import asyncio
import json
import re
import time
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.agent.discovery.models import AnswerType, DiscoveryReport
from app.agent.discovery.outcome import ResearchState, research_outcome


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
            "synthesis_quality": "not_evaluated (needs a human reviewer)",
            "token_usage": "not_evaluated (not recorded by the LLM client)",
        },
    )


async def run_live(keys: list[str], max_iterations: int) -> list[CaseScore]:
    from app.agent.research_agent import ResearchAgent
    from app.config import Settings

    settings = Settings()
    agent = ResearchAgent(settings)
    scores = []
    reports: dict[str, Any] = {}
    for case in [c for c in CASES if c.key in keys]:
        if not case.live:
            print(f"skip {case.key}: {case.notes}")
            continue
        started = time.monotonic()
        try:
            result = await agent.run(case.question, max_iterations=max_iterations)
        except Exception as exc:  # noqa: BLE001 - a failed case is a result to report, not a reason to stop the benchmark
            scores.append(CaseScore(key=case.key, question=case.question, research_state="failed", stop_cause=None,
                                    passed=False, checks={}, failures=[f"run failed: {exc}"[:300]], measures={}))
            continue
        if result.discovery is None:
            scores.append(CaseScore(key=case.key, question=case.question, research_state=None, stop_cause=None, passed=False,
                                    checks={}, failures=["no discovery report"], measures={}))
            continue
        report = DiscoveryReport.model_validate(result.discovery)
        score = score_case(case, report, result.stop_reason, time.monotonic() - started)
        score.measures.update({
            "tool_calls": result.iterations,
            "provider_failure": (report.provider_error or {}).get("category"),
            "strategies": sorted({r.strategy for r in report.searches if r.status != "redundant"}),
            "skipped_repeats": sum(r.status == "redundant" for r in report.searches),
            "rejected_results": len(report.rejected_results),
            "saturation_reason": report.completion.saturation_reason,
        })
        scores.append(score)
        reports[case.key] = result.discovery
    out = settings.output_dir / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    for key, data in reports.items():
        (out / f"{stamp}-{key}-report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    path = out / f"{stamp}.json"
    path.write_text(json.dumps([s.model_dump() for s in scores], indent=2), encoding="utf-8")
    print(f"saved {path}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Run research benchmark cases against the configured cloud model.")
    parser.add_argument("--cases", nargs="*", default=[], help=f"case keys: {' '.join(c.key for c in CASES)}")
    parser.add_argument("--all", action="store_true", help="every live case")
    parser.add_argument("--max-iterations", type=int, default=8)
    args = parser.parse_args()
    keys = [c.key for c in CASES] if args.all else args.cases
    if not keys:
        parser.error("name --cases or use --all")
    for s in asyncio.run(run_live(keys, args.max_iterations)):
        print(f"{'PASS' if s.passed else 'FAIL'} {s.key:15} {s.research_state or '-':22} {s.stop_cause or '-':18} "
              f"{', '.join(s.failures) or ''}")


if __name__ == "__main__":
    main()
