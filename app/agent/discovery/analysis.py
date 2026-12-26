"""Judgements about discovered records. Pure functions: no network and no model."""

import difflib
import math
import re
from collections.abc import Iterable
from datetime import date

from app.agent.discovery.models import DiscoveredItem, SourceAssessment, SourceKind
from app.agent.reference_sources import TOPIC_STOPWORDS, _initialisms, _split_sentences, _topic_words, finding_strength, match_evergreen

# --------------------------------------------------------------------------- deduplication
# A published version outranks a preprint of the same work.
_KIND_RANK = {SourceKind.PEER_REVIEWED: 2, SourceKind.PREPRINT: 1}


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _name_parts(name: str) -> tuple[str, str]:
    words = re.sub(r"[^\w\s-]", " ", name.lower()).split()
    return (words[0], words[-1]) if words else ("", "")


def same_author(a: str, b: str) -> bool:
    """"P. Steel" matches "Piers Steel", but "Paul Steel" does not."""
    (first_a, last_a), (first_b, last_b) = _name_parts(a), _name_parts(b)
    if not last_a or last_a != last_b:
        return False
    if len(first_a) == 1 or len(first_b) == 1:
        return first_a[:1] == first_b[:1]
    return first_a == first_b


def share_author(a: DiscoveredItem, b: DiscoveredItem) -> bool:
    return any(same_author(x, y) for x in a.authors for y in b.authors)


def is_same_work(a: DiscoveredItem, b: DiscoveredItem) -> bool:
    """Same DOI, arXiv ID or record, or the same title by the same people (preprint vs. published version)."""
    if a.reference_id == b.reference_id:
        return True
    if a.is_academic != b.is_academic or (not a.is_academic and a.provider == b.provider):
        return False
    if a.arxiv_id and a.arxiv_id == b.arxiv_id:
        return True
    if a.doi and a.doi == b.doi:
        return True
    title_a, title_b = normalize_title(a.title), normalize_title(b.title)
    if title_a == title_b:
        # Short titles ("Attention", "Editorial") repeat across unrelated papers, and so do unsigned ones.
        return share_author(a, b) or (len(title_a.split()) >= 5 and not (a.authors and b.authors))
    return share_author(a, b) and difflib.SequenceMatcher(None, title_a, title_b).ratio() >= 0.93


def merge_works(kept: DiscoveredItem, other: DiscoveredItem, freeze_text: bool = False) -> DiscoveredItem:
    """One record for one work. Gaps are filled only with values the other record really states.

    ``reference_id`` never changes, because the agent may already have used it. ``freeze_text`` keeps the URL and
    abstract as well, once claims have been quoted from them.
    """
    best, second = (other, kept) if _KIND_RANK.get(other.kind, 0) > _KIND_RANK.get(kept.kind, 0) else (kept, other)
    citations = [c for c in (kept.cited_by_count, other.cited_by_count) if c is not None]
    return best.model_copy(update={
        "reference_id": kept.reference_id,
        "provider": kept.provider,
        "url": kept.url if freeze_text else best.url,
        "abstract": kept.abstract if freeze_text else (best.abstract or second.abstract),
        "published": best.published or second.published,
        "authors": best.authors or second.authors,
        "venue": best.venue or second.venue,
        "doi": best.doi or second.doi,
        "arxiv_id": best.arxiv_id or second.arxiv_id,
        "cited_by_count": max(citations) if citations else None,
        "categories": best.categories or second.categories,
        "source_ids": {**other.source_ids, **kept.source_ids},
        "questions": sorted({*kept.questions, *other.questions}),
    })


def independent_groups(items: Iterable[DiscoveredItem]) -> dict[str, int]:
    """Group works that are not independent confirmations of each other.

    - Works that share an author: two papers by one team are one team.
    - A review and a study it may summarise (``may_summarise``): the review is not an extra team (audit F3). Which
      studies a review includes is unknown without its full text, so the review joins one candidate's group; it never
      joins two primaries together, which would undercount independent studies.
    """
    items = list(items)
    group = {item.reference_id: i for i, item in enumerate(items)}

    def join(a: str, b: str) -> None:
        nonlocal group
        old, new = group[b], group[a]
        if old != new:
            group = {k: new if v == old else v for k, v in group.items()}

    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if share_author(a, b):
                join(a.reference_id, b.reference_id)
    for review, studies in may_summarise(items).items():
        join(studies[0], review)
    return group


_REVIEW_TITLE = re.compile(
    r"meta-?\s?analy|systematic(?:ally)? review|\b(?:scoping|umbrella|narrative|literature|integrative|critical) review"
    r"|\breview of\b|:\s*an?\s+(?:\w+\s+)?review\b|\ba survey (?:of|on)\b", re.I,
)
_REVIEW_ABSTRACT = re.compile(r"\bwe (?:conducted|performed|carried out|present|report) an? (?:systematic review|meta-?\s?analy"
                              r"|scoping review|umbrella review|literature review)", re.I)


def is_review(item: DiscoveredItem) -> bool:
    """A scholarly work that summarises other studies. Only its own title or stated design count: a primary study's
    abstract often cites earlier reviews."""
    return (item.is_academic and item.kind != SourceKind.REFERENCE_WORK
            and bool(_REVIEW_TITLE.search(item.title) or _REVIEW_ABSTRACT.search(item.abstract)))


def may_summarise(items: Iterable[DiscoveredItem]) -> dict[str, list[str]]:
    """For each review, the primary studies in ``items`` it may include: same subject by title, published no later.

    "May": without the review's reference list this is unknown, not established. Reference works are neither.
    """
    items = list(items)
    primaries = [i for i in items if i.is_academic and i.kind != SourceKind.REFERENCE_WORK and not is_review(i)]
    found: dict[str, list[str]] = {}
    for review in (i for i in items if is_review(i)):
        words = _topic_words(review.title) - _SCOPE_GENERIC
        year = _year(review.published)
        candidates = []
        for study in primaries:
            theirs = _topic_words(study.title) - _SCOPE_GENERIC
            smaller = min(len(words), len(theirs))
            study_year = _year(study.published)
            if (smaller and len(words & theirs) >= max(1, math.ceil(smaller / 2))
                    and (year is None or study_year is None or study_year <= year)):
                candidates.append(study.reference_id)
        if candidates:
            found[review.reference_id] = candidates
    return found


def _year(published: str) -> int | None:
    return int(published[:4]) if re.match(r"\d{4}", published or "") else None


# --------------------------------------------------------------------------- source evaluation
_CREDIBILITY = {
    SourceKind.PEER_REVIEWED: 0.75,
    SourceKind.PREPRINT: 0.50,
    SourceKind.SCHOLARLY_OTHER: 0.45,
    # Edited and sourced, but tertiary: good for what a term means, never a finding's primary support.
    SourceKind.REFERENCE_WORK: 0.55,
    SourceKind.IMPLEMENTATION: 0.30,
    SourceKind.DISCUSSION: 0.15,
}
# First match wins, strongest design first.
_METHODS: list[tuple[str, float, str]] = [
    ("systematic review or meta-analysis", 1.0, r"meta-?\s?analy|systematic(?:ally)? review"),
    ("controlled experiment", 0.85, r"randomi[sz]ed|control(?:led)? (?:trial|group|condition)|double-blind"),
    ("experiment or benchmark", 0.65, r"\bexperiments?\b|\bbenchmark|we evaluate|\bablation"),
    ("observational study", 0.55, r"longitudinal|cross-sectional|\bsurvey|cohort|correlation|participants"),
    ("review", 0.50, r"\b(?:this|we|literature|narrative) review"),
]


# Words that describe the kind of overview, not a narrower subject ("a survey of", "challenges", "list of").
_SCOPE_GENERIC = _topic_words(
    "survey surveys review reviews overview introduction primer tutorial general modern recent trends progress state "
    "challenges opportunities perspective perspectives future directions applications evaluation evaluating evaluations "
    "benchmark benchmarks comprehensive systematic critical different types concepts fundamentals principles theory "
    "beginners list history explained everything practice research study studies approaches methods taxonomy"
)
# "LLMs for Arabic", "hallucinations in finance", "machine learning in healthcare": the clause after the preposition.
_QUALIFIER = re.compile(
    r"\b(?:for|in|on|across|among|within)\s+(.+?)(?=\s*(?:[:;,.?!()/]|\band\b|\bwith\b|\bfor\b|\bin\b|\bvia\b|$))", re.I)


def narrow_scope(item: DiscoveredItem, context: set[str]) -> list[str]:
    """The words by which a source's title narrows the subject beyond what was asked; empty for a central source.

    Live runs (23 Dec 2026): "what is an LLM" was answered with surveys of LLMs for Arabic, African languages and
    Italian, and "what is machine learning" with the articles on quantum ML, federated learning and RLHF. Every topic
    word was in their titles, so word overlap rated them as relevant as the main article. ``context`` holds the stems
    of the task, the research questions and the subject's other names: a qualifier the person asked about is not
    narrowing.
    """
    if item.kind == SourceKind.REFERENCE_WORK:
        # "Attention (machine learning)" is the article on attention: the main title is the subject.
        spans = [item.title.split("(")[0].split("/")[-1]]
    elif item.is_academic:
        spans = [m.group(1) for m in _QUALIFIER.finditer(item.title)]
    else:
        return []
    words = [w for span in spans for w in re.findall(r"[a-z]{4,}", span.lower())]
    return list(dict.fromkeys(w for w in words if w not in TOPIC_STOPWORDS and w[:5] not in context
                              and w[:5] not in _SCOPE_GENERIC))


def assess(item: DiscoveredItem, task: str, query: str, today: date | None = None) -> SourceAssessment:
    text = f"{item.title} {item.abstract} {' '.join(item.categories)}"
    method, method_score = "not stated", 0.3
    strength = 0.0
    credibility = _CREDIBILITY[item.kind]
    if item.kind == SourceKind.REFERENCE_WORK:
        method, method_score = "reference work (secondary)", 0.5
    elif item.is_academic:
        for label, score, pattern in _METHODS:
            if re.search(pattern, text, re.I):
                method, method_score = label, score
                break
    if item.is_academic:
        strength = min(1.0, max((finding_strength(s) for s in _split_sentences(item.abstract)), default=0) / 4)
        strength = max(0.0, strength)
        # Stars, points and comments are popularity, so only scholarly citations count here.
        credibility = min(1.0, credibility + min(0.2, math.log10(1 + (item.cited_by_count or 0)) / 15))
    return SourceAssessment(
        relevance=_relevance(text, task, query),
        quality=round(0.45 * credibility + 0.35 * method_score + 0.20 * strength, 2) if item.is_academic
        else round(credibility * 0.5, 2),
        credibility=round(credibility, 2),
        methodology=method,
        evidence_strength=round(strength, 2),
        recency=_recency(item.published, today or date.today()),
    )


def _relevance(text: str, task: str, query: str) -> float:
    have = _topic_words(text) | _initialisms(text)

    def overlap(wanted: set[str]) -> float:
        return len(wanted & have) / len(wanted) if wanted else 0.0

    score = 0.4 * overlap(_topic_words(task)) + 0.6 * overlap(_topic_words(query))
    known = match_evergreen(task)
    if known and any(phrase.strip() in text.lower() for phrase in known["phrases"]):
        score = max(score, 0.8)
    return round(score, 2)


def _recency(published: str, today: date) -> float | None:
    if not re.match(r"\d{4}", published):
        return None
    age = max(0, today.year - int(published[:4]))
    return round(max(0.2, 1.0 - max(0, age - 1) * 0.05), 2)


# --------------------------------------------------------------------------- disagreement
_UP = re.compile(r"\b(?:increas|improv|enhanc|better|benefi|higher|outperform|strengthen|faster)", re.I)
_DOWN = re.compile(
    r"\b(?:decreas|reduc|impair|worse|lower|declin|weaken|slower|fail(?:s|ed)?\b|did not|does not|no (?:significant |reliable )?"
    r"(?:effect|difference|evidence|benefit|improvement))", re.I,
)


def possible_conflict(a: str, b: str) -> bool:
    """A cheap hint that two findings point in opposite directions. The model decides whether they really do."""
    words_a, words_b = _topic_words(a), _topic_words(b)
    shared = len(words_a & words_b) / max(1, min(len(words_a), len(words_b)))
    if shared < 0.35:
        return False
    down_a, down_b = bool(_DOWN.search(a)), bool(_DOWN.search(b))
    return down_a != down_b and bool(_UP.search(b if down_a else a))
