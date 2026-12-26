from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Perspective = Literal["evidence", "critical", "practical", "human"]
# What kind of answer the user's question asks for. Decided by rules from the wording, never by the model, because it
# sets how much evidence a complete answer needs.
AnswerType = Literal["definition", "explanation", "empirical", "open"]
QuestionKind = Literal["definition", "mechanism", "taxonomy", "empirical", "limitation", "application", "context"]
VerificationStatus = Literal[
    "independently_corroborated",  # Confirmed by a claim from a different team.
    "single_source_support",  # Answers a question, but only this team says so.
    "contested",  # Contradicted by a claim from a different team.
    "unverified",  # Answers nothing that was asked, so it was not checked against anything.
    "not_evaluated",  # No model judged the claims; agreement was not checked by meaning.
]


class SourceKind(str, Enum):
    """What a record *is*. Only the first four can carry claims; the last two are context."""

    PEER_REVIEWED = "peer_reviewed"  # Indexed in a journal or proceedings; the index, not us, vouches for review.
    PREPRINT = "preprint"
    SCHOLARLY_OTHER = "scholarly_other"  # Books, theses, reports, or records whose status the source does not state.
    # An encyclopedia or open textbook page (Wikipedia, Wikibooks). A secondary source: it can state what a term
    # means, never confirm a finding independently, and all pages of one wiki count as one team.
    REFERENCE_WORK = "reference_work"
    IMPLEMENTATION = "implementation"
    DISCUSSION = "discussion"


# Kinds whose text may be extracted as claims ("academic" is kept as the historical name).
ACADEMIC_KINDS = {SourceKind.PEER_REVIEWED, SourceKind.PREPRINT, SourceKind.SCHOLARLY_OTHER, SourceKind.REFERENCE_WORK}


class DiscoveredItem(BaseModel):
    """One record in a common shape. Anything the source did not state stays empty or None."""

    reference_id: str
    provider: str
    kind: SourceKind
    url: str
    title: str
    abstract: str = ""
    published: str = ""
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    cited_by_count: int | None = None
    categories: list[str] = Field(default_factory=list)
    # Original identifiers by provider, kept when duplicate records are merged.
    source_ids: dict[str, str] = Field(default_factory=dict)
    engagement: dict[str, int] = Field(default_factory=dict)
    questions: list[int] = Field(default_factory=list)
    # When the page was last revised (wikis have no publication date; ``published`` stays empty for them).
    updated: str = ""

    @property
    def is_academic(self) -> bool:
        return self.kind in ACADEMIC_KINDS


class SourceAssessment(BaseModel):
    """Relevance says "is it about this?"; quality says "can it be trusted?". They are never combined here."""

    relevance: float = Field(ge=0.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    credibility: float = Field(ge=0.0, le=1.0)
    methodology: str
    evidence_strength: float = Field(ge=0.0, le=1.0)
    recency: float | None = Field(default=None, ge=0.0, le=1.0)


class SearchSpec(BaseModel):
    source: str = Field(min_length=2, max_length=40, description="A discovery source name")
    query: str = Field(min_length=2, max_length=160, description="Keywords suited to that source, not a sentence")
    perspective: Perspective = "evidence"
    question: int = Field(default=1, ge=1, le=5, description="1-based index into the research questions")


class ResearchQuestion(BaseModel):
    text: str = Field(min_length=5, max_length=200)
    perspective: Perspective = "evidence"
    # Set by the plan validator (QueryPlanner.validate_plan), not by the model.
    kind: QuestionKind | None = None
    required: bool = True
    added_by: Literal["agent", "planner"] = "agent"
    # Set by the plan validator: what this question contributes to answering the user's question.
    purpose: str = ""


class ResearchPlan(BaseModel):
    """The inspectable plan: what kind of answer is wanted and what a complete answer needs."""

    answer_type: AnswerType
    concepts: list[str] = Field(default_factory=list)
    questions: list[ResearchQuestion] = Field(default_factory=list)
    # Completion criteria that must hold for this answer type; the others are reported but not required.
    required_criteria: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SearchRecord(BaseModel):
    """Trace of one search: what ran, what came back, and how long it took."""

    round: int
    source: str
    query: str
    perspective: Perspective
    question: int
    status: Literal["ok", "empty", "error", "timeout", "rate_limited", "unavailable", "redundant"]
    returned: int = 0
    new_items: int = 0
    duplicates: int = 0
    off_topic: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None
    # Why this search was chosen: "agent" (the agent's own query) or a planner strategy such as "subconcept".
    strategy: str = "agent"
    reason: str = ""
    concept: str = ""  # The query's concept key: reworded queries for one idea share it.

    @property
    def ran(self) -> bool:
        return self.status in ("ok", "empty")


class CompletionReport(BaseModel):
    status: Literal["complete", "saturated", "continue"]
    criteria: dict[str, bool]
    # Criteria this question's answer type needs; empty in runs saved before plans existed (then all are required).
    required_criteria: list[str] = Field(default_factory=list)
    answer_type: AnswerType | None = None
    gaps: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
    question_coverage: float = 0.0
    independent_sources: int = 0
    source_diversity: int = 0
    duplicate_rate: float = 0.0
    last_round_novelty: float | None = None
    # Question number ("0" is the topic itself) -> labels of the claims that answer it.
    answered_by: dict[str, list[str]] = Field(default_factory=dict)
    agreements: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    judged_by: Literal["model", "wording"] = "wording"
    # Only when status is "saturated": why searching stopped. "evidence_insufficient" alone means that materially
    # different strategies ran for every open question and found nothing; the others say the search ran out.
    saturation_reason: Literal[
        "strategies_exhausted", "evidence_insufficient", "budget_exhausted", "no_source_answering", "diminishing_returns"
    ] | None = None
    # Question number -> the strategies already tried for it, in order.
    strategies_tried: dict[str, list[str]] = Field(default_factory=dict)


class SourceRecord(BaseModel):
    """One discovered record as the run judged it. Fields the provider did not state stay None or empty."""

    reference_id: str
    provider: str
    kind: SourceKind
    title: str
    url: str
    authors: list[str] = Field(default_factory=list)
    published: str = ""
    venue: str | None = None
    doi: str | None = None
    source_ids: dict[str, str] = Field(default_factory=dict)
    has_abstract: bool = False
    questions: list[int] = Field(default_factory=list)
    assessment: SourceAssessment
    # How relevance was judged: by the model ("model") or by shared words only ("wording").
    relevance_judged_by: Literal["model", "wording"] = "wording"
    read_status: Literal["extracted", "unusable", "context_only", "unread"] = "unread"
    independence_group: int | None = None
    # For a review: the read studies it may summarise (same subject, published no later). Whether it really includes
    # them is unknown without its reference list, so it shares a team with one of them instead of adding one.
    may_summarise: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    # What was read. Full text is never fetched yet, so every extracted source is "abstract_only".
    # "reference_lead": the opening text of an encyclopedia or textbook page (a reference work has no abstract).
    access: Literal["abstract_only", "reference_lead", "metadata_only", "full_text"] = "abstract_only"
    # A review summarises other studies, so it is not a new, independent experiment.
    primary_or_secondary: Literal["primary", "secondary", "unknown"] = "unknown"
    extracted_claim_ids: list[str] = Field(default_factory=list)


class ClaimAssessment(BaseModel):
    """How one claim was judged against one question. Each dimension is separate; none is a model confidence."""

    question: int  # 0 is the topic itself
    relevance: Literal["answers", "partial", "rejected"]  # rejected: tagged once, then not confirmed for this question
    reason: str = ""
    # "scope": removed because the source is about a narrower subject than a definition question asks.
    judged_by: Literal["review", "focused_check", "confirmation", "wording", "scope"] = "review"


class ClaimRecord(BaseModel):
    """A claim quoted verbatim from a source. ``passage`` is the exact text it came from."""

    label: str  # "<reference ID>#<n>"
    reference_id: str
    claim: str
    passage: str
    passage_location: str = "abstract"
    passage_verbatim: bool  # True when the passage is found word for word in the stored abstract.
    kind: str = "finding"  # "finding" or "background" (no result sentence was found)
    answers: list[int] = Field(default_factory=list)  # 0 is the topic itself
    stance: str | None = None  # "for", "against", "explains", "none"; None when no model judged it
    verification: VerificationStatus = "single_source_support"
    supporting: list[str] = Field(default_factory=list)  # Labels of claims from other teams that confirm it.
    opposing: list[str] = Field(default_factory=list)  # Labels of claims from other teams that contradict it.
    # Per question: answers / partial / rejected, with the reason and who judged it.
    assessments: list[ClaimAssessment] = Field(default_factory=list)
    # By rule, from the claim and its source: "direct" (a result stated by a primary study), "indirect" (a review or
    # reference work reporting it) or "contextual" (background, not a result).
    strength: Literal["direct", "indirect", "contextual"] | None = None

    @field_validator("verification", mode="before")
    @classmethod
    def _legacy_names(cls, value: object) -> object:
        """Runs saved before the verification states were split used three names."""
        return {"corroborated": "independently_corroborated", "single_source": "single_source_support"}.get(value, value)  # type: ignore[arg-type]


class RelationRecord(BaseModel):
    a: str
    b: str
    relation: str
    point: str = ""
    # False when it does not count: same team, or a claim that answers nothing.
    counted: bool = True
    # True when both claims come from one team, so agreement is shared origin rather than confirmation.
    shared_origin: bool = False


class DiscoveryReport(BaseModel):
    """Research-quality summary and execution trace, returned next to the brief."""

    questions: list[ResearchQuestion] = Field(default_factory=list)
    completion: CompletionReport
    searches: list[SearchRecord] = Field(default_factory=list)
    source_latency_ms: dict[str, float] = Field(default_factory=dict)
    items_by_kind: dict[str, int] = Field(default_factory=dict)
    provenance_rate: float = 1.0
    # DOIs that could not be checked against retraction data because the check itself failed.
    retraction_unchecked: list[str] = Field(default_factory=list)
    contradictions: int = 0
    corroborations: int = 0
    # The full evidence base of the run, so it can be inspected after the brief has been cut down to its limits.
    sources: list[SourceRecord] = Field(default_factory=list)
    claims: list[ClaimRecord] = Field(default_factory=list)
    relations: list[RelationRecord] = Field(default_factory=list)
    plan: ResearchPlan | None = None
    # Search results that never entered the pool, each with the reason (off-topic screen, word relevance, retracted).
    rejected_results: list[dict] = Field(default_factory=list)
    # Set when the model provider failed mid-run: category, HTTP status, provider message (redacted), latency.
    provider_error: dict | None = None
    # The provider failed only while the summary was being worded, after every judgement had been made. The research
    # verdict stands; the direct answer quotes the verified claims instead of model wording.
    synthesis_error: dict | None = None
    # Which provider actually answered each model call of the run, and the totals (see app.agent.llm.ProviderLedger).
    # None in reports saved before provider recording existed.
    provider_usage: dict | None = None
    # Added after the run by ResearchAgent: the synthesis, the independent audit and the controller's decision.
    synthesis: dict | None = None
    audit: dict | None = None
    decision: dict | None = None
