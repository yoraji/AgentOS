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
