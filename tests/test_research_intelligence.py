"""Research intelligence: the plan, the completion controller, the synthesis rules and the independent audit.

Deterministic fixtures only: no network and no model. A fake LLM stands in where the model would phrase a synthesis.
"""

import asyncio

import pytest

from app.agent.discovery.audit import audit_research
from app.agent.discovery.models import (
    ClaimRecord,
    CompletionReport,
    DiscoveryReport,
    RelationRecord,
    ResearchQuestion,
    SearchRecord,
    SourceAssessment,
    SourceKind,
    SourceRecord,
)
from app.agent.discovery.outcome import ResearchController, question_outcomes, research_outcome, stop_cause
from app.agent.discovery.planning import REQUIRED_CRITERIA, answer_type, validate_plan
from app.agent.discovery.synthesis import DraftSentence, SynthesisDraft, check_sentence, claim_order, synthesize
from app.agent.evidence_graph import evidence_confidence
from app.agent.reference_sources import extract_reference_claims, is_statement

ALL = {"topic_answered": True, "questions_covered": True, "independent_evidence": True, "cross_checked": True,
       "critical_view_sought": True, "beyond_reference_work": True}


def source(rid, group, *, method="experiment or benchmark", quality=0.7, read="extracted", secondary=False):
    return SourceRecord(
        reference_id=rid, provider="openalex", kind=SourceKind.PEER_REVIEWED, title=f"Paper {rid}", url=f"https://x.org/{rid}",
        authors=[f"Author {group}"], published="2024", assessment=SourceAssessment(
            relevance=0.9, quality=quality, credibility=0.75, methodology=method, evidence_strength=0.5),
        relevance_judged_by="model", read_status=read, independence_group=group,
        primary_or_secondary="secondary" if secondary else "primary",
    )


def claim(label, answers, verification="single_source_support", text=None, kind="finding", supporting=(), verbatim=True):
    text = text or f"Result of {label} shows an effect."
    return ClaimRecord(label=label, reference_id=label.rpartition("#")[0], claim=text, passage=text,
                       passage_verbatim=verbatim, kind=kind, answers=answers, verification=verification,
                       supporting=list(supporting))


def report(*, task_type="empirical", criteria=None, status="complete", questions=None, claims=(), sources=(), relations=(),
           searches=None, coverage=1.0, conflicts=()):
    criteria = {**ALL, **(criteria or {})}
    questions = questions or [ResearchQuestion(text="What was found about the effect?"),
                              ResearchQuestion(text="What limits the evidence?", perspective="critical")]
    answered = {}
    for c in claims:
        for n in c.answers:
            answered.setdefault(str(n), []).append(c.label)
    return DiscoveryReport(
        questions=questions,
        completion=CompletionReport(status=status, criteria=criteria, required_criteria=list(REQUIRED_CRITERIA[task_type]),
                                    answer_type=task_type, question_coverage=coverage, answered_by=answered,
                                    conflicts=list(conflicts), judged_by="model"),
        searches=searches if searches is not None else [
            SearchRecord(round=1, source="openalex", query="q", perspective=q.perspective, question=n, status="ok")
            for n, q in enumerate(questions, 1)
        ],
        sources=list(sources), claims=list(claims), relations=list(relations),
    )


def solid():
    """Two teams answer the topic and both questions, and confirm each other."""
    claims = [claim("a#1", [0, 1, 2], "independently_corroborated", supporting=["b#1"]),
              claim("b#1", [0, 1, 2], "independently_corroborated", supporting=["a#1"])]
    return report(claims=claims, sources=[source("a", 0), source("b", 1)],
                  relations=[RelationRecord(a="a#1", b="b#1", relation="supports", point="Both find the effect.")])


# --------------------------------------------------------------------------- the plan
@pytest.mark.parametrize("task, kind", [
    ("What is an LLM?", "definition"),
    ("How does Transformer attention work?", "explanation"),
    ("Why do octopuses have three hearts?", "explanation"),
    ("Does model scaling improve reasoning?", "empirical"),
    ("Is AI conscious?", "empirical"),
    ("Large language models and society", "open"),
])
def test_answer_type_is_decided_by_rule(task, kind):
    assert answer_type(task) == kind


def test_a_definition_plan_always_asks_what_the_subject_is():
    """A plan about Transformer variants alone does not answer "What is an LLM?"."""
    plan = validate_plan("What is an LLM?", [ResearchQuestion(text="How do Transformer variants differ in efficiency?")])
    assert plan.answer_type == "definition" and plan.questions[0].kind == "definition"
    assert plan.questions[0].added_by == "planner" and plan.notes
    assert "independent_evidence" not in plan.required_criteria  # One authoritative source can define a term.


def test_an_empirical_plan_gets_a_critical_question_and_optional_context():
    plan = validate_plan("Does caffeine improve reaction time?", [
        ResearchQuestion(text="What do trials find about caffeine and reaction time?"),
        ResearchQuestion(text="Where is caffeine used by athletes?", perspective="practical"),
    ])
    critical = [q for q in plan.questions if q.perspective == "critical"]
    assert critical and critical[0].added_by == "planner" and critical[0].required
    assert not next(q for q in plan.questions if q.perspective == "practical").required
    assert set(plan.required_criteria) == set(ALL)


# --------------------------------------------------------------------------- the controller
def test_complete_needs_required_criteria_and_a_passing_audit():
    r = solid()
    assert ResearchController.decide(r, "final_answer").state == "complete"
    failed = audit_research(r, asyncio.run(synthesize(None, "t", r, question_outcomes(r))), question_outcomes(r), 0.95)
    assert failed.audit_status != "failed"
    blocked = type("A", (), {"audit_status": "failed", "blocking_issues": ["made up"]})()
    decision = ResearchController.decide(r, "final_answer", blocked)
    assert decision.state == "partially_complete" and "audit: made up" in decision.reasons


@pytest.mark.parametrize("stop, cause", [
    ("max_iterations_reached (8)", "iteration_budget"),
    ("wall_clock_limit_reached (240.0s)", "time_budget"),
    ("final_answer_with_open_gaps", "agent_insisted"),
    ("cancelled_by_user", "cancelled"),
])
def test_a_spent_budget_is_never_completion(stop, cause):
    r = report(claims=[claim("a#1", [0, 1])], sources=[source("a", 0)], status="continue", coverage=0.5,
               criteria={"questions_covered": False, "independent_evidence": False, "cross_checked": False})
    decision = ResearchController.decide(r, stop)
    assert decision.state == "partially_complete" and decision.stop_cause == cause
    assert decision.open_questions == [2]


def test_budget_exhaustion_with_all_criteria_met_still_reports_why_it_stopped():
    decision = ResearchController.decide(solid(), "max_iterations_reached (8)")
    assert decision.state == "complete" and decision.stop_cause == "iteration_budget"


def test_search_provider_failure_leaves_research_pending():
    r = report(status="saturated", criteria={k: False for k in ALL}, searches=[
        SearchRecord(round=1, source="openalex", query="q", perspective="evidence", question=1, status="timeout")])
    assert stop_cause(r, "final_answer") == "provider_failure"
    assert ResearchController.decide(r, "final_answer").state == "pending_research"


def test_a_definition_completes_on_one_authoritative_source():
    q = [ResearchQuestion(text="What is a large language model, and what defines it?")]
    r = report(task_type="definition", questions=q, claims=[claim("a#1", [0, 1], kind="background")],
               sources=[source("a", 0, method="review", secondary=True)],
               criteria={"independent_evidence": False, "cross_checked": False, "critical_view_sought": False})
    assert ResearchController.decide(r, "final_answer").state == "complete"


def test_optional_questions_do_not_block_completion():
    q = [ResearchQuestion(text="What was found about the effect?"),
         ResearchQuestion(text="Where is it used in practice?", perspective="practical", required=False)]
    r = report(questions=q, claims=solid().claims, sources=solid().sources, relations=solid().relations)
    decision = ResearchController.decide(r, "final_answer")
    assert decision.state == "complete" and decision.open_questions == []


def test_a_stored_decision_is_reused():
    r = solid()
    stored = ResearchController.decide(r, "max_iterations_reached (8)").model_copy(update={"state": "saturated"})
    assert research_outcome(r.model_copy(update={"decision": stored.model_dump()}), "final_answer").state == "saturated"


# --------------------------------------------------------------------------- the synthesis
def test_synthesis_sentences_must_cite_answering_claims_and_their_numbers():
    names = {"C1": claim("a#1", [0], text="Recall fell by 20% after one night without sleep."),
             "C2": claim("b#1", [2], text="Effects were smaller in older adults.")}
    ok, _ = check_sentence(DraftSentence(text="One study reports recall fell by 20%.", claims=["C1"]), names, 0)
    assert ok is not None and ok.strength == "reported" and ok.claims == ["a#1"]
    for text, cited, question, why in [
        ("Sleep loss harms memory.", [], 0, "cites no"),
        ("Recall fell by 35%.", ["C1"], 0, "numbers"),
        ("Older adults are less affected.", ["C2"], 0, "answers the topic"),
        ("Sleep loss always harms memory.", ["C1"], 0, "absolute"),
    ]:
        rejected, reason = check_sentence(DraftSentence(text=text, claims=cited), names, question)
        assert rejected is None and why in reason


def test_strength_is_set_by_rule_not_by_the_model():
    names = {"C1": claim("a#1", [0], "independently_corroborated"), "C2": claim("b#1", [0], "contested")}
    assert check_sentence(DraftSentence(text="Both agree.", claims=["C1"]), names, 0)[0].strength == "established"
    assert check_sentence(DraftSentence(text="They disagree.", claims=["C1", "C2"]), names, 0)[0].strength == "uncertain"


class FakeLLM:
    available = True

    def __init__(self, draft):
        self.draft = draft

    async def complete_json(self, schema, *args, **kwargs):
        return schema.model_validate(self.draft)

    def offline_fallback(self, *args):
        raise AssertionError("not expected")


def test_model_synthesis_is_checked_and_open_questions_are_named():
    r = report(claims=[claim("a#1", [0, 1], text="Caffeine shortened reaction time by 12 ms.")], sources=[source("a", 0)],
               status="continue", coverage=0.5, criteria={"questions_covered": False, "independent_evidence": False})
    llm = FakeLLM({"direct_answer": [{"text": "One trial reports reaction time fell by 12 ms.", "claims": ["C1"]},
                                     {"text": "Caffeine works for everyone by 30 ms.", "claims": ["C1"]}],
                   "questions": [{"number": 2, "sentences": [{"text": "Limits are unknown.", "claims": ["C9"]}]}]})
    syn = asyncio.run(synthesize(llm, "Does caffeine improve reaction time?", r, question_outcomes(r)))
    assert syn.written_by == "model" and [s.text for s in syn.direct_answer] == ["One trial reports reaction time fell by 12 ms."]
    assert len(syn.rejected) == 2 and any("Q2 is not answered" in x for x in syn.cannot_establish)
    assert any("abstract" in x for x in syn.cannot_establish)


def test_foundational_sources_lead_definitions():
    """A specialised Transformer paper must not become the main explanation of what an LLM is."""
    q = [ResearchQuestion(text="What is a large language model, and what defines it?")]
    r = report(task_type="definition", questions=q, sources=[source("narrow", 0, quality=0.9), source("review", 1, quality=0.6, secondary=True)],
               claims=[claim("narrow#1", [0, 1]), claim("review#1", [0, 1], kind="background")])
    r.plan = validate_plan("What is an LLM?", q)
    assert claim_order(r)[0].label == "review#1"


# --------------------------------------------------------------------------- the audit
def _audit(r, confidence=0.5, synthesis=None):
    outcomes = question_outcomes(r)
    syn = synthesis or asyncio.run(synthesize(None, "t", r, outcomes))
    return audit_research(r, syn, outcomes, confidence)


def test_audit_rejects_a_confirmation_from_the_same_team():
    r = solid()
    r.sources[1].independence_group = 0
    a = _audit(r)
    assert a.audit_status == "failed" and any("no other team" in x for x in a.verification_failures)


def test_audit_rejects_confidence_stronger_than_the_coverage():
    r = report(claims=[claim("a#1", [0, 1])], sources=[source("a", 0)], coverage=0.5, status="continue",
               criteria={"questions_covered": False})
    a = _audit(r, confidence=0.89)
    assert a.audit_status == "failed" and any("0.89" in x for x in a.blocking_issues)
    assert a.missing_questions == ["Q2: What limits the evidence?"]


def test_audit_rejects_non_verbatim_passages_and_missing_answers():
    r = report(claims=[claim("a#1", [1], verbatim=False)], sources=[source("a", 0)], criteria={"topic_answered": False})
    a = _audit(r)
    assert any("word for word" in x for x in a.verification_failures)
    assert any("original question" in x for x in a.blocking_issues)


def test_audit_requires_contradictions_in_the_synthesis():
    r = solid()
    r.relations = [RelationRecord(a="a#1", b="b#1", relation="contradicts", point="Opposite results.")]
    syn = asyncio.run(synthesize(None, "t", r, question_outcomes(r))).model_copy(update={"disagreements": []})
    assert any("contradict" in x for x in _audit(r, synthesis=syn).blocking_issues)


def test_a_sound_run_passes_the_audit_with_the_abstract_warning():
    a = _audit(solid(), confidence=0.9)
    assert a.audit_status == "passed_with_warnings" and not a.blocking_issues
    assert any("abstracts" in x for x in a.warnings) and len(a.checks_run) >= 8


# --------------------------------------------------------------------------- evidence hygiene and confidence
def test_author_lists_and_venue_headers_are_not_claims():
    assert not is_statement("Ekaterina Fadeeva, Roman Vashurin, Akim Tsvigun, Artem Vazhentsev, Sergey Petrakov.")
    assert not is_statement("Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing.")
    assert is_statement("We found that larger models were better calibrated, though gains were small.")
    data = extract_reference_claims(
        "Ann Lee, Bo Chan, Cy Diaz, Di Ek, Ed Fo. We show that calibration error falls with model size in 12 benchmarks.", "u")
    assert [c["claim"] for c in data["claims"]] == ["We show that calibration error falls with model size in 12 benchmarks."]


def test_confidence_falls_when_questions_stay_open():
    """A live run reported 0.89 with two of three questions unanswered."""
    full = evidence_confidence(independent_sources=4, corroborated=2, contradicted=0, quality=0.8, coverage=1.0, critical_view=True)[0]
    third = evidence_confidence(independent_sources=4, corroborated=2, contradicted=0, quality=0.8, coverage=0.33, critical_view=True)
    assert full > 0.85 and third[0] <= 0.60 and any("33%" in x for x in third[1])


def test_old_verification_names_still_load():
    old = ClaimRecord.model_validate({"label": "a#1", "reference_id": "a", "claim": "c", "passage": "c",
                                      "passage_verbatim": True, "verification": "corroborated"})
    assert old.verification == "independently_corroborated"


# --------------------------------------------------------------------------- regressions from the live "What is an LLM?" run
def test_echoed_labels_are_removed_not_counted_as_numbers():
    """The model copied "[single source; answers=topic,Q1]" into its text; the "1" was read as an invented number."""
    names = {"C1": claim("a#1", [0, 1], text="Transformer models are the foundation of modern LLMs.")}
    ok, why = check_sentence(DraftSentence(
        text="Transformer models are the foundation of modern LLMs [single source; answers=topic,Q1].", claims=["C1"]), names, 0)
    assert why is None and ok.text == "Transformer models are the foundation of modern LLMs."


def test_for_and_against_mean_nothing_for_a_definition():
    from app.agent.discovery.session import DiscoverySession

    session = DiscoverySession(task="What is an LLM?")
    session.stance = {"a#1": "for", "b#1": "against"}
    assert session.opposing_results() == []
    session.task = "Does caffeine improve reaction time?"
    assert len(session.opposing_results()) == 1


def test_surveys_count_as_secondary_but_polls_do_not():
    from app.agent.discovery.session import _OVERVIEW, _POLL

    assert _OVERVIEW.search("A Comprehensive Survey of Hallucination Mitigation Techniques")
    assert _POLL.search("A survey of 70 clinicians on hallucinations")


def test_a_definition_plan_asks_how_the_thing_works():
    """The live "What is an LLM?" plan asked about definition, limits, uses and impact, but never how LLMs work."""
    plan = validate_plan("What is an LLM?", [
        ResearchQuestion(text="What is the precise technical definition and architecture of a Large Language Model?"),
        ResearchQuestion(text="What are the limitations and failure modes of LLMs?", perspective="critical"),
        ResearchQuestion(text="How are LLMs practically applied and fine-tuned?", perspective="practical"),
        ResearchQuestion(text="What is the societal impact of LLMs?", perspective="human"),
    ])
    added = [q for q in plan.questions if q.added_by == "planner"]
    assert [q.kind for q in added] == ["mechanism"] and "trained" in added[0].text
    assert len(plan.questions) == 5 and plan.questions[1] is not None


@pytest.mark.parametrize("text, perspective, kind, required", [
    # From the live hallucination run: a mechanism question read as a definition, a limitation labelled "practical".
    ("What are the underlying neural network mechanisms causing LLMs to hallucinate?", "evidence", "mechanism", True),
    ("What are the limitations of current calibration and uncertainty quantification methods?", "practical", "limitation", True),
    ("What is the precise technical definition and architecture of a Large Language Model?", "evidence", "definition", True),
    ("How are LLMs practically applied and fine-tuned for real-world tasks?", "practical", "application", False),
])
def test_questions_are_classified_by_what_they_ask(text, perspective, kind, required):
    plan = validate_plan("Why do LLMs hallucinate?", [ResearchQuestion(text=text, perspective=perspective)])
    q = next(x for x in plan.questions if x.text == text)
    assert (q.kind, q.required) == (kind, required)


def test_coverage_counts_optional_questions_too():
    """A run showed 100% coverage while an (optional) question had no evidence at all."""
    from app.agent.discovery.planning import QueryPlanner, ResearchCompletionEvaluator
    from app.agent.discovery.session import DiscoverySession
    from app.agent.discovery.sources import SourceRegistry

    session = DiscoverySession(task="Why do LLMs hallucinate?")
    session.set_questions([ResearchQuestion(text="What causes hallucination?"),
                           ResearchQuestion(text="Where are LLMs used in industry?", perspective="practical")])
    report = ResearchCompletionEvaluator(QueryPlanner(SourceRegistry())).evaluate(session)
    assert report.question_coverage == 0.0 and not report.criteria["questions_covered"]


def test_a_definition_answered_with_a_related_topic_fails_the_audit():
    """Live: "What is an LLM?" was answered with cited sentences about hallucination and passed as complete."""
    q = [ResearchQuestion(text="What is a large language model, and what defines it?"),
         ResearchQuestion(text="What are the failure modes of LLMs?", perspective="critical")]
    r = report(task_type="definition", questions=q, sources=[source("a", 0), source("b", 1)],
               claims=[claim("a#1", [0, 2], "independently_corroborated", text="LLMs tend to hallucinate.", supporting=["b#1"]),
                       claim("b#1", [0, 2], "independently_corroborated", text="Hallucination is a key concern.", supporting=["a#1"]),
                       claim("a#2", [1], text="An LLM is a neural network trained to predict the next token.")],
               criteria={"independent_evidence": False, "cross_checked": False, "critical_view_sought": False})
    r.plan = validate_plan("What is an LLM?", q)
    r.questions = r.plan.questions
    from app.agent.discovery.synthesis import QuestionSynthesis, Synthesis, SynthesisSentence
    wrong = Synthesis(written_by="model", direct_answer=[SynthesisSentence(text="LLMs tend to hallucinate.", claims=["a#1"], strength="established")],
                      questions=[QuestionSynthesis(number=1, text=q[0].text, status="partially_answered")])
    a = audit_research(r, wrong, question_outcomes(r), 0.6)
    assert a.audit_status == "failed" and any("does not define" in x for x in a.blocking_issues)
    assert ResearchController.decide(r, "final_answer", a).state == "partially_complete"
    assert claim_order(r)[0].label == "a#2"  # The defining claim leads the synthesis.
