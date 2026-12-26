"""Weaknesses from the Phase 1 ResearchAgent audit (Dec 2026), pinned as deterministic tests. No network, no model.

F1 (question type from first words), F2 (Wikipedia-only definitions), F3 (review vs. original study) and F7 (acronyms)
were first pinned as strict xfails and are fixed; these tests keep them from coming back. The rest check gates that
already worked (unsupported claims) and the benchmark measures added for the audit. A newly found weakness goes here as
an ``xfail(strict=True)`` test stating the wanted behaviour, so it cannot be fixed or reintroduced silently.
"""

import pytest

from app.agent.discovery.analysis import assess, independent_groups, is_review, may_summarise
from app.agent.discovery.audit import audit_research
from app.agent.discovery.benchmark import CASES, score_case
from app.agent.discovery.models import DiscoveredItem, ResearchQuestion, SourceKind
from app.agent.discovery.outcome import question_outcomes
from app.agent.discovery.planning import QueryPlanner, ResearchCompletionEvaluator, answer_type
from app.agent.discovery.session import DiscoverySession
from app.agent.discovery.sources import SourceRegistry
from app.agent.discovery.synthesis import DraftSentence, Synthesis, SynthesisSentence, check_sentence
from app.agent.reference_sources import _initialisms, _topic_words
from tests.test_research_intelligence import claim, report, source, solid

CASE = {c.key: c for c in CASES}


def item(rid, title, kind, authors, abstract=None, published="2024"):
    return DiscoveredItem(
        reference_id=rid, provider="x", kind=kind, url=f"https://x.org/{rid}", title=title, published=published,
        abstract=abstract or f"We found that {title.lower()} matters in a controlled study of many adults.",
        authors=authors, source_ids={},
    )


def answering_session(task, items, question):
    """A judged session where every item's one claim answers the topic and every planned question."""
    session = DiscoverySession(task=task)
    session.set_questions([ResearchQuestion(text=question, perspective="evidence")])
    for x in items:
        session.pool[x.reference_id] = x
        session.claims[x.reference_id] = {"claims": [{"claim": x.abstract, "source_url": x.url, "evidence": x.abstract,
                                                      "kind": "finding"}], "limitations": []}
        session.answers[f"{x.reference_id}#1"] = {0, *range(1, len(session.questions) + 1)}
    session.judged = True
    return session


def evaluate(session):
    return ResearchCompletionEvaluator(QueryPlanner(SourceRegistry())).evaluate(session)


# --------------------------------------------------------------------------- F2: Wikipedia-only definitions
WIKI = item("wiki:en.wikipedia.org:1", "Large language model", SourceKind.REFERENCE_WORK, ["Wikipedia contributors"],
            "A large language model (LLM) is a machine learning model trained on a vast amount of text.")


def test_a_definition_is_not_complete_on_wikipedia_alone():
    session = answering_session("What is an LLM?", [WIKI], "What is a large language model and how is it defined?")
    report = evaluate(session)
    assert report.status != "complete"
    assert not report.criteria["beyond_reference_work"] and "beyond_reference_work" in report.required_criteria
    assert any("only reference works" in g for g in report.gaps)


def test_a_definition_is_complete_with_wikipedia_and_a_scholarly_source():
    session = answering_session("What is an LLM?", [WIKI, LLM_SURVEY], "What is a large language model and how is it defined?")
    report = evaluate(session)
    assert report.criteria["beyond_reference_work"] and report.status == "complete"


def test_the_audit_names_the_missing_scholarly_source():
    r = report(task_type="definition", claims=[claim("w#1", [0, 1])], sources=[source("w", 0)])
    r.completion.criteria["beyond_reference_work"] = False
    audit = audit_research(r, Synthesis(written_by="model"), question_outcomes(r), confidence=0.5)
    assert any("scholarly source" in m for m in audit.missing_evidence)


def test_the_benchmark_measures_reference_work_only_answers():
    r = report(task_type="definition", claims=[claim("w#1", [0, 1])], sources=[source("w", 0)])
    r.sources[0].kind = SourceKind.REFERENCE_WORK
    score = score_case(CASE["llm"], r, "final_answer")
    assert score.measures["reference_work_only_topic"] is True
    assert score.measures["topic_source_kinds"] == ["reference_work"]
    assert score_case(CASE["scaling"], solid(), "final_answer").measures["reference_work_only_topic"] is False


# --------------------------------------------------------------------------- F3: review vs original study
ORIGINAL = item("doi:orig", "Caffeine and reaction time", SourceKind.PEER_REVIEWED, ["Jane Smith"])
REVIEW = item("doi:review", "Caffeine and reaction time: a systematic review", SourceKind.PEER_REVIEWED, ["Ann Lee"])


def test_a_review_and_an_original_study_are_not_two_independent_confirmations():
    session = answering_session("Does caffeine improve reaction time?", [ORIGINAL, REVIEW],
                                "Does caffeine shorten reaction time in adults?")
    assert evaluate(session).independent_sources < 2
    assert may_summarise([ORIGINAL, REVIEW]) == {REVIEW.reference_id: [ORIGINAL.reference_id]}


SECOND = item("doi:orig2", "Caffeine dose and reaction time in athletes", SourceKind.PEER_REVIEWED, ["Raj Patel"])


def test_independence_groups_authors_reviews_and_wikis():
    groups = independent_groups([ORIGINAL, SECOND, REVIEW, WIKI,
                                 item("wiki:2", "List of large language models", SourceKind.REFERENCE_WORK,
                                      ["Wikipedia contributors"])])
    assert groups[REVIEW.reference_id] == groups[ORIGINAL.reference_id]
    assert groups[ORIGINAL.reference_id] != groups[SECOND.reference_id]  # A review never merges two primary studies.
    assert groups[WIKI.reference_id] == groups["wiki:2"]  # Pages of one wiki are one team.


@pytest.mark.parametrize("other", [
    item("doi:later", "Caffeine and reaction time", SourceKind.PEER_REVIEWED, ["Kim Ode"], published="2026"),  # newer
    item("doi:off", "Sleep loss and memory consolidation", SourceKind.PEER_REVIEWED, ["Kim Ode"]),  # other subject
])
def test_a_review_stays_independent_of_studies_it_cannot_include(other):
    assert not may_summarise([REVIEW, other])
    assert len(set(independent_groups([REVIEW, other]).values())) == 2


def test_a_review_alone_and_primary_abstracts_that_cite_reviews():
    assert len(set(independent_groups([REVIEW]).values())) == 1
    cites = item("doi:c", "Caffeine and reaction time in shift workers", SourceKind.PEER_REVIEWED, ["Lu Wen"],
                 "Earlier systematic reviews were mixed; we found that caffeine shortened reaction time in 80 workers.")
    assert not is_review(cites) and is_review(REVIEW)
    assert is_review(item("doi:m", "Caffeine trials", SourceKind.PEER_REVIEWED, ["Lu Wen"],
                          "We conducted a meta-analysis of 40 trials."))


# --------------------------------------------------------------------------- F1: question type from first words
@pytest.mark.parametrize("question", [
    "What is the evidence that social media harms teens?",  # causal
    "What is the link between sugar and diabetes?",  # associational
])
def test_causal_and_associational_questions_are_not_definitions(question):
    assert answer_type(question) == "empirical"


@pytest.mark.parametrize("question", [
    "What is an LLM?", "What is causal inference?", "What is evidence-based medicine?", "What is harm reduction?",
    "What is a harmful algal bloom?", "What are neural networks?", "Define machine learning",
])
def test_subjects_that_mention_evidence_or_harm_stay_definitions(question):
    assert answer_type(question) == "definition"


# --------------------------------------------------------------------------- F7: acronyms
LLM_SURVEY = item("p:1", "A Survey of Large Language Models", SourceKind.PEER_REVIEWED, ["A B"],
                  "We found that large language models generate fluent text across many tasks.")


def test_acronym_topics_have_topic_words():
    assert _topic_words("What is an LLM?") == {"llm"}
    assert "rag" in _topic_words("How does RAG work?")
    assert "llm" in _topic_words("how do LLMs reason") and "llm" in _topic_words("what is an llm")


def test_ordinary_short_words_and_shouted_titles_are_not_acronyms():
    assert _topic_words("What is an LLM?") & {"is", "an"} == set()
    assert _topic_words("CAFFEINE AND REACTION TIME") == {"caffe", "react", "time"}
    assert not _initialisms("caffeine") and "llm" not in _topic_words("A Survey of Large Language Models")


def test_a_spelled_out_title_is_relevant_to_its_acronym():
    assert assess(LLM_SURVEY, "What is an LLM?", "LLM").relevance > 0
    rag = item("p:2", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", SourceKind.PEER_REVIEWED,
               ["C D"], "We found that retrieval-augmented generation improves factual answers on open-domain tasks.")
    assert assess(rag, "How does RAG work?", "RAG").relevance > 0


# --------------------------------------------------------------------------- unsupported claims (gates that work)
def test_a_synthesis_sentence_without_evidence_blocks_the_audit():
    r = solid()
    synthesis = Synthesis(written_by="model", direct_answer=[
        SynthesisSentence(text="Caffeine makes everyone faster.", claims=[], strength="reported")])
    audit = audit_research(r, synthesis, question_outcomes(r), confidence=0.6)
    assert audit.audit_status == "failed"
    assert audit.unsupported_claims == ["Caffeine makes everyone faster."]


def test_drafted_sentences_with_unsupported_numbers_or_no_citation_are_rejected():
    names = {c.label: c for c in solid().claims}
    ok, why = check_sentence(DraftSentence(text="Reaction time fell by 40%.", claims=["a#1"]), names, 0)
    assert ok is None and "numbers" in why
    ok, why = check_sentence(DraftSentence(text="Reaction time fell.", claims=[]), names, 0)
    assert ok is None and why == "cites no extracted claim"
    ok, why = check_sentence(DraftSentence(text="The result shows an effect.", claims=["a#1"]), names, 0)
    assert ok is not None and why is None
