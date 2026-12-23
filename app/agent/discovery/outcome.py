"""What a finished research run established, derived only from its DiscoveryReport. Pure functions, no model.

The model may say it is finished; these rules say what that finish is worth. They are deliberately strict: a run that
stopped with open questions is never reported as complete.
"""

from typing import Literal, Protocol

from pydantic import BaseModel, Field

from app.agent.discovery.models import DiscoveryReport

ResearchState = Literal[
    "planning", "investigating", "partially_complete", "complete", "insufficient_evidence", "contested", "saturated",
    # Infrastructure, not evidence: the run stopped because a provider was unavailable, and can be resumed.
    "pending_evaluation",  # The model provider failed: evidence was gathered but not (fully) judged.
    "pending_research",  # No search provider answered: no evidence could be gathered.
    "blocked",  # Runs saved before 23 Dec 2026 used this for both of the above.
    "failed",
]
# States that say "the infrastructure stopped this run", never "the evidence is weak".
PENDING_STATES = frozenset({"pending_evaluation", "pending_research"})
QuestionStatus = Literal["unanswered", "partially_answered", "answered", "contested", "insufficient_evidence"]

QUESTION_STATUS_RULES = {
    "answered": "Claims from at least two independent sources (no shared author) answer it.",
    "partially_answered": "Claims answer it, but all of them come from one source or one team.",
    "contested": "Claims that answer it are contradicted by an independent source.",
    "insufficient_evidence": "Searches for it ran, but no extracted claim answers it.",
    "unanswered": "No search for it ran and no claim answers it.",
}


class QuestionOutcome(BaseModel):
    number: int
    text: str
    perspective: str
    status: QuestionStatus
    claim_labels: list[str] = Field(default_factory=list)
    independent_sources: int = 0
    searches_run: int = 0
    reason: str


StopCause = Literal[
    "criteria_met",  # Every required criterion held when the agent finished.
    "diminishing_returns",  # The agent finished after searches stopped finding anything new.
    "agent_insisted",  # The agent finished twice against the completion check.
    "iteration_budget",
    "time_budget",
    "provider_failure",  # No search provider answered.
    "model_failure",  # The model provider failed mid-run (classified ProviderError); the partial work was kept.
    "repeated_actions",
    "cancelled",
    "unknown",
]
STOP_CAUSE_TEXT = {
    "criteria_met": "The completion criteria held.",
    "diminishing_returns": "Searching had stopped finding anything new.",
    "agent_insisted": "The agent finished although the completion check still listed gaps.",
    "iteration_budget": "The tool-call budget ran out. A spent budget is not a finished investigation.",
    "time_budget": "The time limit ran out. A spent budget is not a finished investigation.",
    "provider_failure": "No search provider answered, so no evidence could be gathered.",
    "model_failure": "The model provider failed during the investigation. What was gathered before the failure is "
                     "kept but was not fully judged, so the investigation is pending evaluation, not finished. "
                     "It can be resumed when a provider is available.",
    "repeated_actions": "The agent repeated the same action and was stopped.",
    "cancelled": "The investigation was cancelled.",
    "unknown": "The reason the research stopped was not recorded.",
}


SATURATION_TEXT = {
    "strategies_exhausted": "The search strategies available for the open questions were used up. That says nothing "
                            "about whether the questions can be answered; the gaps below remain.",
    "budget_exhausted": "The search budget was used up; the gaps below remain.",
    "no_source_answering": "No search source was answering; the gaps below remain.",
    "diminishing_returns": "Two rounds in a row brought almost nothing new; the gaps below remain.",
}


class ResearchOutcome(BaseModel):
    state: ResearchState
    reasons: list[str]
    questions: list[QuestionOutcome]
    open_questions: list[int]
    stop_cause: StopCause = "unknown"
    audit_status: str | None = None


def question_outcomes(report: DiscoveryReport) -> list[QuestionOutcome]:
    groups = {s.reference_id: s.independence_group for s in report.sources}
    claims = {c.label: c for c in report.claims}
    outcomes = []
    for number, question in enumerate(report.questions, 1):
        labels = list(report.completion.answered_by.get(str(number), []))
        teams = {groups.get(claims[x].reference_id) for x in labels if x in claims}
        teams.discard(None)
        searches = sum(1 for r in report.searches if r.question == number and r.status in ("ok", "empty"))
        contested = any(claims[x].verification == "contested" for x in labels if x in claims)
        # Claims judged to answer only part of the question never make it "answered", however many teams state them.
        only_partial = bool(labels) and all(
            any(a.question == number and a.relevance == "partial" for a in claims[x].assessments)
            for x in labels if x in claims
        )
        if contested:
            status: QuestionStatus = "contested"
        elif labels and len(teams) >= 2 and not only_partial:
            status = "answered"
        elif labels:
            status = "partially_answered"
        elif searches:
            status = "insufficient_evidence"
        else:
            status = "unanswered"
        outcomes.append(QuestionOutcome(
            number=number, text=question.text, perspective=question.perspective, status=status, claim_labels=labels,
            independent_sources=len(teams), searches_run=searches, reason=QUESTION_STATUS_RULES[status],
        ))
    return outcomes


def stop_cause(report: DiscoveryReport, stop_reason: str | None) -> StopCause:
    reason = stop_reason or ""
    if reason == "provider_failure":
        return "model_failure"
    if report.searches and not any(r.ran for r in report.searches):
        return "provider_failure"
    if reason == "final_answer":
        return "criteria_met" if report.completion.status == "complete" else "diminishing_returns"
    for prefix, cause in (
        ("final_answer_with_open_gaps", "agent_insisted"), ("max_iterations", "iteration_budget"),
        ("wall_clock", "time_budget"), ("cancelled", "cancelled"), ("repeated_action", "repeated_actions"),
    ):
        if reason.startswith(prefix):
            return cause  # type: ignore[return-value]
    return "unknown"


class ResearchController:
    """Decides the research state of a finished run. The model proposes; these rules decide.

    ``complete`` needs every criterion the question's answer type requires and an audit that did not fail. A spent
    budget, a finish the agent insisted on, or a failed audit can never produce ``complete``.
    """

    @staticmethod
    def decide(report: DiscoveryReport, stop_reason: str | None, audit: "AuditLike | None" = None) -> ResearchOutcome:
        completion = report.completion
        questions = question_outcomes(report)
        planned = dict(enumerate(report.questions, 1))
        open_questions = [
            q.number for q in questions
            if q.status in ("unanswered", "insufficient_evidence") and (q.number not in planned or planned[q.number].required)
        ]
        conflicts = bool(completion.conflicts) or any(c.verification == "contested" for c in report.claims)
        required = completion.required_criteria or list(completion.criteria)
        failing = [name for name in required if not completion.criteria.get(name, False)]
        reasons = [f"criterion not met: {name}" for name in failing]
        cause = stop_cause(report, stop_reason)
        audit_failed = audit is not None and audit.audit_status == "failed"
        if cause == "provider_failure" and not report.claims:
            state: ResearchState = "pending_research"
            reasons.insert(0, STOP_CAUSE_TEXT[cause])
        elif cause == "model_failure":
            # Never complete, and never "insufficient evidence": the judge stopped, so a criterion that does not hold
            # is unverified, not failed. Live run (23 Dec 2026): a location refusal mid-review read as "no claim
            # answers the topic" although three claims did.
            state = "pending_evaluation"
            reasons = [STOP_CAUSE_TEXT[cause]] + [
                f"not verified (evaluation did not finish): {name}" for name in failing]
        elif not completion.criteria.get("topic_answered", False):
            state = "insufficient_evidence"
            reasons.insert(0, "No extracted claim answers the topic itself.")
        elif conflicts:
            state = "contested"
            reasons.insert(0, "Independent sources report contradicting results.")
        elif completion.status == "complete" and not failing and not audit_failed:
            state = "complete"
            reasons = ["Every required completion criterion holds and the audit found no blocking issue."]
        elif completion.status == "complete" and not failing:
            state = "partially_complete"
            reasons = ["The completion criteria hold, but the audit found blocking issues."]
        elif completion.status == "saturated" and completion.saturation_reason == "evidence_insufficient":
            state = "insufficient_evidence"
            reasons.insert(0, "Several materially different search strategies ran for the open questions and found no "
                              "answering evidence; the gaps below remain.")
        elif completion.status == "saturated":
            state = "saturated"
            reasons.insert(0, SATURATION_TEXT.get(completion.saturation_reason or "",
                                                  "More searching had stopped finding anything new; the gaps below remain."))
        else:
            state = "partially_complete"
            reasons.insert(0, STOP_CAUSE_TEXT[cause])
        if audit_failed and audit is not None:
            prefix = "audit (unverified, evaluation did not finish)" if state in PENDING_STATES else "audit"
            reasons += [f"{prefix}: {x}" for x in audit.blocking_issues]
        return ResearchOutcome(
            state=state, reasons=reasons, questions=questions, open_questions=open_questions, stop_cause=cause,
            audit_status=audit.audit_status if audit is not None else None,
        )


class AuditLike(Protocol):
    audit_status: str
    blocking_issues: list[str]


def research_outcome(report: DiscoveryReport, stop_reason: str | None) -> ResearchOutcome:
    """The decision stored with the run, or, for runs saved before the controller existed, the decision now."""
    if report.decision:
        return ResearchOutcome.model_validate(report.decision)
    return ResearchController.decide(report, stop_reason)
