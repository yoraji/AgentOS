from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

Perspective = Literal["evidence", "critical", "practical", "human"]


class SourceKind(str, Enum):
    """What a record *is*. Only the first three can carry findings; the last two are context."""

    PEER_REVIEWED = "peer_reviewed"  # Indexed in a journal or proceedings; the index, not us, vouches for review.
    PREPRINT = "preprint"
    SCHOLARLY_OTHER = "scholarly_other"  # Books, theses, reports, or records whose status the source does not state.
    IMPLEMENTATION = "implementation"
    DISCUSSION = "discussion"


ACADEMIC_KINDS = {SourceKind.PEER_REVIEWED, SourceKind.PREPRINT, SourceKind.SCHOLARLY_OTHER}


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

    @property
    def ran(self) -> bool:
        return self.status in ("ok", "empty")


class CompletionReport(BaseModel):
    status: Literal["complete", "saturated", "continue"]
    criteria: dict[str, bool]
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
