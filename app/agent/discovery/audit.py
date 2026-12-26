"""The research auditor: an independent check of the finished evidence base and its synthesis.

Rules only, no model: the model that wrote the synthesis must not be the judge of it. The auditor never repairs
anything. It names what is wrong and what research would fix it, and a failed audit keeps a run from being complete.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.agent.discovery.models import DiscoveryReport
from app.agent.discovery.outcome import QuestionOutcome
from app.agent.discovery.synthesis import Synthesis

AuditStatus = Literal["passed", "passed_with_warnings", "failed"]

# Above this, a confidence figure claims more than research with open questions can support.
MAX_CONFIDENCE_WITH_OPEN_QUESTIONS = 0.75

_MISSING_EVIDENCE = {
    "topic_answered": "a claim that answers the question itself",
    "questions_covered": "claims that answer every required research question",
    "independent_evidence": "a second, independent team whose findings answer the question",
    "cross_checked": "a finding on the question confirmed or contradicted by a second team",
    "critical_view_sought": "a completed search for limitations or contradicting results",
    "beyond_reference_work": "a scholarly source, not only an encyclopedia or textbook page, that answers the question",
}


class AuditReport(BaseModel):
    audit_status: AuditStatus
    blocking_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_questions: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    verification_failures: list[str] = Field(default_factory=list)
    required_actions: list[str] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)


def audit_research(
    report: DiscoveryReport, synthesis: Synthesis, questions: list[QuestionOutcome], confidence: float | None
) -> AuditReport:
    audit = AuditReport(audit_status="passed")
    claims = {c.label: c for c in report.claims}
    sources = {s.reference_id: s for s in report.sources}
    completion = report.completion
    required = completion.required_criteria or list(completion.criteria)

    audit.checks_run.append("the original question is answered")
    if not completion.criteria.get("topic_answered", False):
        audit.blocking_issues.append("No extracted claim answers the original question.")
        audit.required_actions.append("Search for and read sources that address the question itself.")

    audit.checks_run.append("every required research question is addressed")
    planned = {n: q for n, q in enumerate(report.questions, 1)}
    for q in questions:
        if q.status in ("unanswered", "insufficient_evidence") and planned.get(q.number) is not None and planned[q.number].required:
            audit.missing_questions.append(f"Q{q.number}: {q.text}")
    if audit.missing_questions:
        audit.blocking_issues.append(f"{len(audit.missing_questions)} required research question(s) have no answering evidence.")
        audit.required_actions.append("Run narrower searches for the open questions, or report them as unanswerable.")

    audit.checks_run.append("required evidence is present")
    for name in required:
        if not completion.criteria.get(name, False) and name != "questions_covered":
            audit.missing_evidence.append(_MISSING_EVIDENCE.get(name, name))

    audit.checks_run.append("every passage is quoted word for word")
    for c in report.claims:
        if not c.passage_verbatim:
            audit.verification_failures.append(f"{c.label}: its passage is not found word for word in the source.")

    audit.checks_run.append("independent confirmations come from different teams")
    for c in report.claims:
        if c.verification != "independently_corroborated":
            continue
        own = sources.get(c.reference_id)
        others = [sources.get(claims[x].reference_id) for x in c.supporting if x in claims]
        if not own or not any(o and o.independence_group != own.independence_group for o in others):
            audit.verification_failures.append(f"{c.label} is marked independently confirmed, but no other team confirms it.")
    if audit.verification_failures:
        audit.blocking_issues.append(f"{len(audit.verification_failures)} verification failure(s) in the evidence base.")

    audit.checks_run.append("the synthesis answers the question and cites evidence")
    topic_claims = [c for c in report.claims if 0 in c.answers]
    if topic_claims and not synthesis.direct_answer:
        audit.blocking_issues.append("The synthesis gives no direct answer although claims answer the question.")
    defining = [n for n, q in enumerate(report.questions, 1) if q.kind == "definition"]
    if report.plan and report.plan.answer_type == "definition" and synthesis.direct_answer and defining:
        # A live "What is an LLM?" run answered with sentences about hallucination: related, cited, and not a definition.
        cited = {x for s in synthesis.direct_answer for x in s.claims}
        if not any(set(claims[x].answers) & set(defining) for x in cited if x in claims):
            audit.blocking_issues.append(
                "The direct answer does not define the subject: none of its claims answers the definition question."
            )
            audit.required_actions.append("Find a foundational source (a survey or review) that defines the subject.")
    for sentence in [*synthesis.direct_answer, *(s for q in synthesis.questions for s in q.sentences)]:
        cited = [claims[x] for x in sentence.claims if x in claims]
        if not cited:
            audit.unsupported_claims.append(sentence.text)
        elif sentence.strength == "established" and not all(c.verification == "independently_corroborated" for c in cited):
            audit.blocking_issues.append(f"Stated as established on single-source evidence: {sentence.text[:200]}")
    if audit.unsupported_claims:
        audit.blocking_issues.append(f"{len(audit.unsupported_claims)} synthesis sentence(s) cite no evidence.")
    if synthesis.rejected:
        audit.warnings.append(
            f"{len(synthesis.rejected)} drafted sentence(s) were removed because the evidence did not support them."
        )

    audit.checks_run.append("contradictions are represented")
    if any(r.counted and r.relation == "contradicts" for r in report.relations) and not synthesis.disagreements:
        audit.blocking_issues.append("Sources contradict each other, but the synthesis does not say so.")
    if completion.judged_by != "model":
        audit.warnings.append(
            "Agreement and contradiction were estimated from wording, not judged by meaning; "
            "'no contradiction found' means it was not checked properly."
        )

    audit.checks_run.append("the confidence matches the coverage")
    if confidence is not None and completion.question_coverage < 1 and confidence > MAX_CONFIDENCE_WITH_OPEN_QUESTIONS:
        audit.blocking_issues.append(
            f"Confidence {confidence:.2f} is stronger than research with {completion.question_coverage:.0%} question coverage supports."
        )

    audit.checks_run.append("limitations of the evidence are stated")
    read = [s for s in report.sources if s.read_status == "extracted"]
    if read and all(s.access == "abstract_only" for s in read):
        audit.warnings.append("All evidence comes from abstracts; no full text was read.")
    elif read and all(s.access == "reference_lead" for s in read):
        audit.warnings.append("All evidence comes from reference works (encyclopedia or textbook pages): secondary "
                              "sources, not research findings.")
    elif read and all(s.access in ("abstract_only", "reference_lead") for s in read):
        audit.warnings.append("Evidence comes from abstracts and reference-work pages; no full text was read.")
    useless = [c for c in report.claims if not c.answers]
    if report.claims and len(useless) / len(report.claims) > 0.5:
        audit.warnings.append(f"{len(useless)} of {len(report.claims)} extracted claims answer nothing that was asked.")

    if audit.blocking_issues:
        audit.audit_status = "failed"
    elif audit.warnings:
        audit.audit_status = "passed_with_warnings"
    audit.required_actions = list(dict.fromkeys(audit.required_actions))
    return audit
