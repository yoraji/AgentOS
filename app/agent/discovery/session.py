"""The research session: what is known so far, the two ReAct tools that extend it, and the final brief."""

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.discovery.analysis import (
    assess, independent_groups, is_same_work, may_summarise, merge_works, narrow_scope, possible_conflict,
)
from app.agent.discovery.domains import match_domain
from app.agent.discovery.judge import FIT_RELEVANCE, ClaimRelation, EvidenceJudge
from app.agent.discovery.models import (
    ClaimAssessment,
    ClaimRecord,
    CompletionReport,
    DiscoveredItem,
    DiscoveryReport,
    RelationRecord,
    ResearchPlan,
    ResearchQuestion,
    SearchRecord,
    SearchSpec,
    SourceAssessment,
    SourceKind,
    SourceRecord,
)
from app.agent.discovery.planning import (
    QueryPlanner,
    ResearchCompletionEvaluator,
    answer_type,
    concept_key,
    _REFERENCE_FIRST,
    is_redundant,
    keywords,
    question_kind,
    validate_plan,
)
from app.agent.discovery.sources import (
    DiscoveryExecutor,
    SearchCache,
    SourceRegistry,
    arxiv_item,
    default_registry,
    openalex_item,
    retracted_dois,
)
from app.agent.evidence_graph import EvidenceGraph, evidence_confidence
from app.agent.react.state import ReActState
from app.agent.reference_sources import (
    _split_sentences,
    _topic_words,
    build_reference_brief,
    extract_reference_claims,
    is_statement,
)
from app.config import Settings
from app.schemas import EvidenceNode, EvidenceNodeType, EvidenceRelation, ResearchBrief

logger = logging.getLogger(__name__)

MAX_SEARCHES = 12  # Per research run, whatever the iteration budget.
MIN_RELEVANCE = 0.45
MIN_ABSTRACT_CHARS = 80
NARROW_RANK = 0.6  # A narrower source still serves its own sub-question, so it is ranked lower, not dropped.


class DiscoverArgs(BaseModel):
    questions: list[ResearchQuestion] = Field(
        default_factory=list, max_length=5,
        description="First call: 2-5 distinct questions that together answer the user's question, each about a "
                    "different aspect (no two about the same thing). Add a critical question when the topic needs "
                    "one, and practical or human questions only when the topic is about them. Later calls: leave empty.",
    )
    searches: list[SearchSpec] = Field(
        min_length=1, max_length=4, description="Run together; pick only sources that fit the question"
    )
    max_results: int = Field(default=6, ge=1, le=10)


class ExtractEvidenceArgs(BaseModel):
    reference_ids: list[str] = Field(min_length=1, max_length=5, description="IDs listed by discover or search_references")


@dataclass
class DiscoverySession:
    task: str
    questions: list[ResearchQuestion] = field(default_factory=list)
    pool: dict[str, DiscoveredItem] = field(default_factory=dict)
    assessments: dict[str, SourceAssessment] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)  # ID of a merged duplicate -> ID of the kept record.
    claims: dict[str, dict[str, Any]] = field(default_factory=dict)  # Shared with state.artifacts["ref_claims"].
    retracted: set[str] = field(default_factory=set)  # DOIs.
    retraction_unchecked: set[str] = field(default_factory=set)
    unusable: set[str] = field(default_factory=set)  # Nothing extractable, or rejected by the agent as irrelevant.
    records: list[SearchRecord] = field(default_factory=list)
    round: int = 0
    # Relevance judged by the model, per reference. Absent where only shared words were compared.
    fit: dict[str, float] = field(default_factory=dict)
    # The current evidence review: claim label -> numbers of the questions it answers (0 is the topic itself).
    answers: dict[str, set[int]] = field(default_factory=dict)
    stance: dict[str, str] = field(default_factory=dict)  # Claim label -> "for", "against", "explains" or "none".
    relations: list[ClaimRelation] = field(default_factory=list)
    judged: bool = False
    plan: ResearchPlan | None = None
    # Question number -> labels already checked against that question alone, so no claim is asked about twice.
    focused: dict[int, set[str]] = field(default_factory=dict)
    # (label, question) -> (relevance, reason, judged by): how each claim was judged against each question, including
    # tags that were later rejected. Kept apart from ``answers`` so the report can explain every decision.
    judgements: dict[tuple[str, int], tuple[str, str, str]] = field(default_factory=dict)
    # (source, normalised query) -> (strategy, reason), for searches the planner suggested.
    suggested: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    # Results that never entered the pool, with the reason, so wrongly discarded results can be found afterwards.
    rejected: list[dict[str, Any]] = field(default_factory=list)

    @property
    def subject(self) -> set[str]:
        return set(keywords(self.task, 3))

    def exhausted_concepts(self) -> set[str]:
        """Concepts that ran without anything new on two sources, or twice on one: rewording them again is pointless."""
        runs: dict[str, list[SearchRecord]] = {}
        for r in self.records:
            if r.ran:
                runs.setdefault(r.concept or concept_key(r.query, self.subject), []).append(r)
        return {c for c, rs in runs.items() if len(rs) >= 2 and not any(r.new_items for r in rs)}

    def sufficiency(self, label: str, question: int) -> str | None:
        found = self.judgements.get((label, question))
        return found[0] if found else None

    def set_questions(self, questions: list[ResearchQuestion]) -> None:
        """Questions pass the plan validator first: it decides which are required and adds missing ones."""
        self.plan = validate_plan(self.task, questions)
        self.questions = self.plan.questions

    @property
    def attempted(self) -> list[SearchSpec]:
        """Searches that were answered. A failed one may be tried again; the registry handles cooldowns."""
        return [SearchSpec(**r.model_dump(include=set(SearchSpec.model_fields))) for r in self.records if r.ran]

    @property
    def searches_left(self) -> int:
        return MAX_SEARCHES - sum(r.status not in ("redundant", "unavailable") for r in self.records)

    def resolve(self, reference_id: str) -> str:
        return self.aliases.get(reference_id, reference_id)

    def add(
        self, item: DiscoveredItem, query: str, trusted: bool = False, fit: float | None = None
    ) -> Literal["new", "duplicate", "off_topic"]:
        """``fit`` is the model's relevance judgement; it replaces the shared-word estimate."""
        assessment = assess(item, self.task, query)
        known = self.known(item)
        if known:
            kept = known.reference_id
            merged = merge_works(known, item, freeze_text=kept in self.claims)
            self.pool[kept] = merged
            if item.reference_id != kept:
                self.aliases[item.reference_id] = kept
            relevance = self.fit.get(kept, max(assessment.relevance, self.assessments[kept].relevance))
            self.assessments[kept] = assess(merged, self.task, query).model_copy(update={"relevance": relevance})
            return "duplicate"
        if fit is not None:
            assessment = assessment.model_copy(update={"relevance": fit})
        if item.doi in self.retracted:
            return "off_topic"
        if not trusted and (is_retracted(item) or assessment.relevance < MIN_RELEVANCE):
            return "off_topic"
        if fit is not None:
            self.fit[item.reference_id] = fit
        self.pool[item.reference_id] = item
        self.assessments[item.reference_id] = assessment
        return "new"

    def known(self, item: DiscoveredItem) -> DiscoveredItem | None:
        return next((k for k in self.pool.values() if is_same_work(k, item)), None)

    def scope_context(self) -> set[str]:
        """Stems of everything the person asked about: the task, the questions and the subject's other names."""
        domain = match_domain(self.task)
        text = " ".join([self.task, *(q.text for q in self.questions), *(domain.synonyms if domain else ())])
        return _topic_words(text)

    def narrow(self, item: DiscoveredItem) -> list[str]:
        """Only for "what is X": there a sub-topic is not the subject. For "does X do Y" every study has a population
        or setting ("in adults"), and the topic check already judges whether it is the one asked about."""
        if answer_type(self.task) != "definition":
            return []
        return narrow_scope(item, self.scope_context())

    def rank(self, item: DiscoveredItem) -> float:
        a = self.assessments[item.reference_id]
        return a.relevance * a.quality * (NARROW_RANK if self.narrow(item) else 1.0)

    def main_paper_rank(self, item: DiscoveredItem) -> tuple[bool, float]:
        """For choosing the main paper when the agent names none: one that is directly about the topic, and an overview
        before a narrow study of equal quality."""
        a = self.assessments[item.reference_id]
        return (a.relevance >= FIT_RELEVANCE["direct"] and not self.narrow(item),
                a.quality + (0.15 if "review" in a.methodology else 0.0))

    def broad_questions(self) -> set[int]:
        """The topic itself (0) and its definition questions: only a source about the whole subject answers these."""
        return {0} | {n for n, q in enumerate(self.questions, 1) if (q.kind or question_kind(q, self.task)) == "definition"}

    def limit_narrow_answers(self) -> None:
        """A source about a narrower subject keeps its answers to specific questions, never to the topic or definition.

        "The work identifies 42 supported African languages" was counted as answering "What is an LLM?" (23 Dec 2026).
        """
        broad = self.broad_questions()
        for label, found in self.answers.items():
            if not found & broad:
                continue
            item = self.pool.get(self.resolve(label.rpartition("#")[0]))
            words = self.narrow(item) if item is not None else []
            if not words:
                continue
            for number in found & broad:
                self.judgements[(label, number)] = (
                    "rejected", f"from a source about a narrower subject ({', '.join(words[:3])}); it cannot define or "
                                "answer the whole topic", "scope")
            found -= broad

    def labels_answering(self, question: int | None = None) -> list[str]:
        """Labels of extracted claims that answer this question, or any question."""
        return [
            label for label in self.labelled_claims()
            if (found := self.answers.get(label)) and (question is None or question in found)
        ]

    def sources_answering(self, question: int | None = None) -> list[DiscoveredItem]:
        """Papers count as evidence only for what their claims answer, however relevant the title looked."""
        ids = dict.fromkeys(label.rpartition("#")[0] for label in self.labels_answering(question))
        return [self.pool[i] for i in ids if i in self.pool]

    def cross_source_relations(self, on_topic: bool = False) -> list[ClaimRelation]:
        """Judged relations that can count: both claims answer something, and a team cannot confirm itself.

        ``on_topic`` keeps those about the topic itself; agreement on a side question does not verify the main answer.
        """
        useful, topical = set(self.labels_answering()), set(self.labels_answering(0))
        groups = independent_groups(self.pool[i] for i in self.claims if i in self.pool)
        valid = []
        for relation in self.relations:
            a, b = relation.a.rpartition("#")[0], relation.b.rpartition("#")[0]
            if not {relation.a, relation.b} <= useful or a == b or a not in groups or b not in groups:
                continue
            if relation.relation == "supports" and groups[a] == groups[b]:
                continue
            if on_topic and not {relation.a, relation.b} & topical:
                continue
            valid.append(relation)
        return valid

    def opposing_results(self) -> list[ClaimRelation]:
        """Sources that answer the topic in opposite ways, one pair of claims for each pair of sources.

        Derived from the judgement of each claim, because a model often fails to list conflicting pairs itself. Only
        for yes/no questions: "for" and "against" mean nothing for "What is an LLM?" (a live run was marked contested
        because a RetNet result and a hallucination survey were read as opposite answers to a definition)."""
        found: dict[tuple[str, str], ClaimRelation] = {}
        if answer_type(self.task) not in ("empirical", "open"):
            return []
        # Only claims that still answer the topic itself: a proxy study's result cannot contest it.
        off_topic = {x for (x, q), (rel, _, _) in self.judgements.items() if q == 0 and rel != "answers"}
        for a in (x for x, s in self.stance.items() if s == "for" and x not in off_topic):
            for b in (x for x, s in self.stance.items() if s == "against" and x not in off_topic):
                pair = a.rpartition("#")[0], b.rpartition("#")[0]
                if pair[0] != pair[1]:
                    found.setdefault(pair, ClaimRelation(
                        a=a, b=b, relation="contradicts", point=f"Opposite results on the topic: {self.task}"[:400],
                    ))
        return list(found.values())

    def review_by_wording(self) -> None:
        """Estimate the review from shared words, for runs without a model. Two subject words make a claim on-topic."""
        asked = [" ".join(keywords(q.text, 20)) for q in self.questions]
        vocabulary = _topic_words(" ".join([self.task, *asked, *(s.query for s in self.attempted)])) - {"limit", "throu"}
        needed = min(2, len(vocabulary))
        claims = self.labelled_claims()
        self.answers = {
            label: {0, *self.pool[label.rpartition("#")[0]].questions} for label, c in claims.items()
            if c["kind"] != "background" and len(vocabulary & _topic_words(c["claim"])) >= needed
        }
        self.relations = []
        useful = [(label, claims[label]["claim"]) for label in self.answers]
        for n, (a, text_a) in enumerate(useful):
            for b, text_b in useful[n + 1:]:
                if possible_conflict(text_a, text_b):
                    self.relations.append(ClaimRelation(a=a, b=b, relation="contradicts", point="Opposite wording on a shared subject"))
                elif EvidenceGraph.similar_claims(text_a, text_b):
                    self.relations.append(ClaimRelation(a=a, b=b, relation="supports", point="Similar wording"))
        self.judged = False

    def without(self, reference_ids: Any) -> "DiscoverySession":
        """This session minus papers the agent calls irrelevant. The original keeps them: the answer that names
        them may be rejected, and evidence that was already read must not be lost by that."""
        dropped = {self.resolve(str(i)) for i in reference_ids} if isinstance(reference_ids, list) else set()
        dropped &= set(self.claims)
        return replace(
            self, claims={i: c for i, c in self.claims.items() if i not in dropped}, unusable=self.unusable | dropped
        )

    def unread_candidates(self) -> list[DiscoveredItem]:
        """Unread papers, best first; those by new authors lead, because they can add independent evidence."""
        read = self.sources_answering(0)
        groups_read = len(set(independent_groups(read).values()))
        unread = [
            i for i in self.pool.values()
            if i.is_academic and len(i.abstract) >= MIN_ABSTRACT_CHARS
            and i.reference_id not in self.claims and i.reference_id not in self.unusable
        ]
        return sorted(
            unread,
            key=lambda i: (len(set(independent_groups([*read, i]).values())) > groups_read, self.rank(i)),
            reverse=True,
        )

    def labelled_claims(self) -> dict[str, dict[str, Any]]:
        return {
            f"{i}#{n}": c for i, data in self.claims.items() if i in self.pool for n, c in enumerate(data["claims"], 1)
        }


# A survey or review of a field summarises other work; "a survey of clinicians" is a study, not an overview.
_OVERVIEW = re.compile(r"\b(?:survey|review|overview|tutorial|primer|introduction to)\b", re.I)
_POLL = re.compile(r"\bsurvey (?:of|among) (?:\d+\s+)?(?:clinicians|participants|respondents|students|patients|users|adults)", re.I)


def extract_reference_work_claims(text: str, url: str) -> dict[str, Any]:
    """The opening statements of an encyclopedia or textbook page: there a page says what its subject is.

    They are background, not results: a reference work can state what a term means, never report a finding.
    """
    sentences = [x for x in _split_sentences(text) if is_statement(x)][:3]
    if not sentences:
        raise ValueError("No statement sentence found in the page's opening text")
    return {"claims": [{"claim": x, "source_url": url, "evidence": x, "kind": "background"} for x in sentences],
            "limitations": []}


def claim_strength(kind: str, item: DiscoveredItem, method: str) -> Literal["direct", "indirect", "contextual"]:
    """How directly a claim supports what it is used for, by rule: never by model confidence."""
    if kind == "background":
        return "contextual"
    if item.kind == SourceKind.REFERENCE_WORK or "review" in method or "meta-analysis" in method:
        return "indirect"
    return "direct"


def is_retracted(item: DiscoveredItem) -> bool:
    return bool(re.match(r"\W*(?:retracted|withdrawn)\b", item.title, re.I))


class DiscoveryToolkit:
    """Binds the sources to a ReAct run. One instance per ResearchAgent, one session per run."""

    def __init__(self, settings: Settings, registry: SourceRegistry | None = None) -> None:
        self.registry = registry or default_registry(settings)
        cache = SearchCache(settings.output_dir / ".discovery_cache", settings.discovery_cache_hours)
        self.executor = DiscoveryExecutor(self.registry, cache)
        self.planner = QueryPlanner(self.registry)
        self.evaluator = ResearchCompletionEvaluator(self.planner)
        self.judge = EvidenceJudge(settings)
        # Set by ResearchAgent when the model provider failed in this run: no further model call is made.
        self.model_failed = False
        # Set by ResearchAgent.run for one run: receives observable research events (never model reasoning).
        self.on_event: Callable[[str, dict[str, Any]], None] | None = None

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event_type, {"agent_name": "ResearchAgent", **data})
        except Exception:  # noqa: BLE001 - a broken listener must not stop research; it is logged, not hidden
            logger.exception("Research event listener failed for %s", event_type)

    def _emit_status(self, report: CompletionReport) -> None:
        self._emit("research.status", {
            "status": report.status, "criteria": report.criteria, "gaps": report.gaps,
            "question_coverage": report.question_coverage, "independent_sources": report.independent_sources,
            "answered_by": report.answered_by, "agreements": report.agreements, "conflicts": report.conflicts,
            "next_actions": report.next_actions, "judged_by": report.judged_by,
        })

    @staticmethod
    def session(state: ReActState) -> DiscoverySession:
        session = state.artifacts.get("discovery")
        if session is None:
            claims = state.artifacts.setdefault("ref_claims", {})
            session = state.artifacts["discovery"] = DiscoverySession(task=state.task, claims=claims)
        _absorb_single_source_results(session, state)
        return session

    async def review(self, session: DiscoverySession) -> None:
        """Bring the evidence review up to date; the scope rule applies after every step that can add an answer."""
        await self._review(session)
        session.limit_narrow_answers()

    async def _review(self, session: DiscoverySession) -> None:
        if not session.questions:
            session.set_questions(self.planner.default_questions(session.task))
        claims = session.labelled_claims()
        if self.model_failed:
            # No model call after a provider failure. Judged claims keep their verdicts; claims read afterwards answer
            # nothing, because counting them unjudged would overstate what the evidence shows.
            return
        if session.judged and set(claims) <= set(session.answers):
            await self._focus(session)
            return
        titles = {i.reference_id: i.title for i in session.pool.values()}
        verdict = await self.judge.review(session.task, session.questions, claims, titles)
        if verdict is None:
            session.review_by_wording()
            for label, found in session.answers.items():
                for q in found:
                    session.judgements[(label, q)] = ("answers", "shares the subject's words (no model judged it)", "wording")
            return
        valid = range(len(session.questions) + 1)
        # A claim keeps its first verdict: progress must not flicker because the model judged the same text again.
        # A claim the model skipped answers nothing, so silence never counts as evidence.
        given = {v.claim: {n for n in v.answers if n in valid} for v in verdict.claims}
        earlier = session.answers if session.judged else {}
        fresh = [label for label in claims if label not in earlier]
        session.answers = {**{label: set(given.get(label, set())) for label in claims}, **earlier}
        for label in fresh:
            for q in session.answers[label]:
                session.judgements.setdefault((label, q), ("answers", "tagged by the review of all claims", "review"))
        session.stance = {**{v.claim: v.topic for v in verdict.claims}, **(session.stance if session.judged else {})}
        # Confirm first: a claim that does not really answer the topic must not create a for/against conflict.
        await self._confirm(session, fresh)
        pairs = {frozenset((r.a, r.b)): r for r in (session.relations if session.judged else [])}
        for relation in [*session.opposing_results(), *verdict.relations]:
            pairs.setdefault(frozenset((relation.a, relation.b)), relation)
        session.relations = list(pairs.values())
        session.judged = True
        await self._focus(session)

    async def _confirm(self, session: DiscoverySession, labels: list[str]) -> None:
        """A claim the broad review tagged with several questions is checked against each of them on its own.

        Live run: one book blurb ("computer programs that learn from data") was accepted as answering the topic and
        three questions, one of them about human-machine interaction. A tag that the per-question check does not
        confirm is removed, and the rejection is kept with its reason. The topic itself (0) is not re-checked here.
        """
        claims = session.labelled_claims()
        if answer_type(session.task) in ("empirical", "open"):
            await self._confirm_topic(session, [x for x in labels if 0 in session.answers.get(x, ())], claims)
        multi = {label: session.answers.get(label, set()) - {0} for label in labels}
        multi = {label: qs for label, qs in multi.items() if len(qs) >= 2}
        for number in sorted({q for qs in multi.values() for q in qs}):
            if number > len(session.questions):
                continue
            candidates = [label for label, qs in multi.items() if number in qs]
            result = await self.judge.answering(
                session.task, session.questions[number - 1].text, {x: claims[x]["claim"] for x in candidates})
            if result is None:
                return
            session.focused.setdefault(number, set()).update(candidates)
            for label in candidates:
                reason = result.reasons.get(label, "")
                if label in result.answers:
                    session.judgements[(label, number)] = ("answers", reason or "confirmed against this question alone", "confirmation")
                elif label in result.partial:
                    session.judgements[(label, number)] = ("partial", reason or "answers part of this question", "confirmation")
                else:
                    session.answers[label].discard(number)
                    session.judgements[(label, number)] = (
                        "rejected", "tagged by the review of all claims, but not confirmed when checked against this "
                                    "question alone", "confirmation")

    async def _confirm_topic(self, session: DiscoverySession, labels: list[str], claims: dict[str, dict[str, Any]]) -> None:
        """For a yes/no question, a claim answers the topic only if it is about exactly what was asked.

        Live benchmark: "Does listening to whale song improve sourdough rising?" was marked contested, because studies of
        sound on beer fermentation and biogas digesters were accepted as answering it and their opposite results were
        set against each other. Evidence about another organism, product or setting is at most partial: it is kept for
        the sub-questions it answers, but it neither answers the topic nor makes it contested.
        """
        if not labels:
            return
        question = (f"{session.task} Count only evidence about exactly this subject and setting; a study of a "
                    "different organism, product, process or setting is at most partial.")
        result = await self.judge.answering(session.task, question, {x: claims[x]["claim"] for x in labels})
        if result is None:
            return
        for label in labels:
            reason = result.reasons.get(label, "")
            if label in result.answers:
                session.judgements[(label, 0)] = ("answers", reason or "about exactly what the topic asks", "confirmation")
                continue
            session.answers[label].discard(0)
            session.judgements[(label, 0)] = (
                "partial" if label in result.partial else "rejected",
                reason or "not about exactly the subject and setting the topic asks about", "confirmation")

    async def _focus(self, session: DiscoverySession, limit: int = 20) -> None:
        """Check each open required question on its own against the claims not yet checked for it.

        One review that judges every claim against every question at once misses answers to narrow questions (seen in
        live runs: calibration results never counted for a calibration question). The narrow check only adds answers
        for questions that are still open, never removes one, and never touches the topic itself.
        """
        claims = session.labelled_claims()
        for number, question in enumerate(session.questions, 1):
            if not question.required or session.labels_answering(number):
                continue
            checked = session.focused.setdefault(number, set())
            fits = {i.reference_id for i in session.pool.values() if number in i.questions}
            candidates = sorted(
                (label for label in claims if label not in checked),
                key=lambda label: (label.rpartition("#")[0] not in fits, label),
            )[:limit]
            if not candidates:
                continue
            result = await self.judge.answering(session.task, question.text, {x: claims[x]["claim"] for x in candidates})
            if result is None:
                return
            checked |= set(candidates)
            for label in result.any:
                session.answers.setdefault(label, set()).add(number)
                relevance = "answers" if label in result.answers else "partial"
                session.judgements[(label, number)] = (
                    relevance, result.reasons.get(label, "") or "found by the check of this question alone", "focused_check")

    @staticmethod
    async def _check_retractions(session: DiscoverySession, found: list[DiscoveredItem]) -> None:
        """Only OpenAlex filters retracted papers itself. A failed check is reported, not treated as a clean result."""
        dois = sorted({i.doi for i in found if i.is_academic and i.doi and session.known(i) is None})
        try:
            session.retracted |= await retracted_dois(dois)
            session.retraction_unchecked -= set(dois)
        except Exception as exc:  # noqa: BLE001 - research can go on; the report names the unchecked papers
            logger.warning("Retraction check failed for %d DOIs: %s", len(dois), exc)
            session.retraction_unchecked |= set(dois)

    async def _screen(self, session: DiscoverySession, found: list[DiscoveredItem]) -> dict[str, tuple[float, list[int]]] | None:
        """Judge new records before they enter the pool. None when no model judged them."""
        fresh = {i.reference_id: i for i in found if not is_retracted(i) and session.known(i) is None}
        verdicts = await self.judge.screen(session.task, session.questions, list(fresh.values()))
        if verdicts is None:
            return None
        valid = range(1, len(session.questions) + 1)
        return {i: (FIT_RELEVANCE[v.fit], [n for n in v.questions if n in valid]) for i, v in verdicts.items()}

    # ------------------------------------------------------------------ tools
    async def discover(self, args: dict[str, Any], state: ReActState) -> dict[str, Any]:
        parsed = DiscoverArgs.model_validate(args)
        session = self.session(state)
        if not session.questions:
            session.set_questions(parsed.questions or self.planner.default_questions(state.task))
            assert session.plan is not None
            self._emit("research.questions_set", {
                "questions": [
                    {"number": n, "text": q.text, "perspective": q.perspective, "kind": q.kind, "required": q.required,
                     "added_by": q.added_by}
                    for n, q in enumerate(session.questions, 1)
                ],
                "stated_by": "agent" if parsed.questions else "default_planner",
                "answer_type": session.plan.answer_type, "required_criteria": session.plan.required_criteria,
                "plan_notes": session.plan.notes,
            })
        session.round += 1

        runnable: list[SearchSpec] = []
        exhausted = session.exhausted_concepts()
        skipped: list[str] = []
        for spec in parsed.searches:
            spec = spec.model_copy(update={"question": min(spec.question, len(session.questions))})
            concept = concept_key(spec.query, session.subject)
            why = ("it repeats an earlier search on this source" if is_redundant(spec, session.attempted + runnable, session.subject)
                   else f"the concept '{concept}' already found nothing new on two searches" if concept in exhausted else None)
            if why:
                session.records.append(SearchRecord(round=session.round, status="redundant", concept=concept,
                                                    reason=why, **spec.model_dump()))
                skipped.append(f"- {spec.source} '{spec.query[:60]}': skipped, {why}")
            elif len(runnable) < session.searches_left:
                runnable.append(spec)
        reference = self._reference_first(session, runnable)
        if reference is not None:
            runnable.insert(0, reference)
        if not runnable:
            summary = ("No search was run: each one repeats an earlier search, its concept is exhausted, or the search "
                       "budget is used up. Change the concept, the source type or the provider, not the wording.\n"
                       + "\n".join(skipped))
            return {"summary": summary, "status_text": _describe(self.evaluator.evaluate(session))}

        fresh: list[str] = []
        self._emit("discovery.searches_started", {
            "round": session.round,
            "searches": [s.model_dump() for s in runnable],
            "skipped_as_redundant": [r.model_dump(include={"source", "query", "question"}) for r in session.records
                                     if r.round == session.round and r.status == "redundant"],
        })
        outcomes = await self.executor.run(runnable, session.round, parsed.max_results)
        found = [item for _, items in outcomes for item in items]
        screened, _ = await asyncio.gather(self._screen(session, found), self._check_retractions(session, found))
        rejected: list[dict[str, Any]] = []
        for record, items in outcomes:
            record.strategy, record.reason = session.suggested.get(
                (record.source, " ".join(record.query.lower().split())), ("agent", "the agent's own query"))
            record.concept = concept_key(record.query, session.subject)
            for item in items:
                # With a model, a record serves the questions it was judged to fit, not the one that was searched for.
                fit, questions = (None, [record.question]) if screened is None else screened.get(item.reference_id, (None, []))
                verdict = session.add(item.model_copy(update={"questions": questions}), record.query, fit=fit)
                record.new_items += verdict == "new"
                record.duplicates += verdict == "duplicate"
                record.off_topic += verdict == "off_topic"
                if verdict == "new":
                    fresh.append(item.reference_id)
                elif verdict == "off_topic":
                    if item.doi in session.retracted or is_retracted(item):
                        why = "retracted"
                    elif fit is not None:
                        why = "judged off-topic by the model screen"
                    else:
                        why = f"too few words shared with the topic (below {MIN_RELEVANCE})"
                    rejected.append({"reference_id": item.reference_id, "title": item.title[:200], "source": record.source,
                                     "query": record.query, "reason": why})
            session.records.append(record)
        session.rejected += rejected

        if not session.judged:
            await self.review(session)  # New search terms widen the wording estimate.
        records = [r for r in session.records if r.round == session.round]
        report = self.evaluator.evaluate(session)
        self._emit("discovery.searches_completed", {
            "round": session.round,
            "results": [r.model_dump(exclude={"round"}) for r in records if r.status != "redundant"],
            "screened_by": "wording" if screened is None else "model",
            "new_sources": [
                {"reference_id": i, "title": session.pool[i].title[:200], "kind": session.pool[i].kind.value,
                 "relevance": session.assessments[i].relevance, "quality": session.assessments[i].quality}
                for i in fresh
            ][:20],
            "rejected": rejected[:20],
            "pool_size": len(session.pool),
            "retraction_unchecked": len(session.retraction_unchecked),
        })
        self._emit_status(report)
        if not any(r.ran for r in records):
            failures = "; ".join(f"{r.source}: {r.status} ({r.error})" for r in records)
            raise RuntimeError(f"No source answered: {failures}\n{_describe(report)}")
        lines = ["Searches:", *skipped]
        for r in records:
            if r.status == "redundant":
                continue
            outcome = f"{r.new_items} new, {r.duplicates} duplicate, {r.off_topic} off-topic" if r.ran else f"{r.status} {r.error or ''}"
            lines.append(f"- {r.source} '{r.query[:50]}' [{r.strategy}]: {outcome}")
        ranked = sorted((session.pool[i] for i in fresh), key=session.rank, reverse=True)
        lines.append("New, best first (relevance/quality):")
        lines += [self._line(session, item) for item in ranked[:8]]
        if not ranked:
            lines.append("- none. Do not reword the same idea: search a related concept, another source type (survey, "
                         "textbook, encyclopedia) or another provider. 'Useful next' lists untried strategies.")
        return {
            "summary": "\n".join(lines), "status_text": _describe(report),
            "new_items": len(fresh), "completion": report.model_dump(),
        }

    def _reference_first(self, session: DiscoverySession, runnable: list[SearchSpec]) -> SearchSpec | None:
        """An encyclopedia search for a definition question that has not had one.

        The model picks its own searches, and for "what is an LLM / machine learning" it picked only papers: no
        Wikipedia search in any run before 23 Dec 2026. Papers assume the definition rather than state it, so those
        runs failed ("no academic source with a usable abstract") or rested a basic definition on a new preprint.
        """
        if len(runnable) >= session.searches_left:
            return None
        tried = session.attempted + runnable
        for number, question in enumerate(session.questions, 1):
            if (question.kind or question_kind(question, session.task)) != "definition":
                continue
            if any(s.source in _REFERENCE_FIRST and s.question == number for s in tried):
                continue
            for strategy in self.planner.strategies(session, number):
                source = next((s for s in strategy.sources if s in _REFERENCE_FIRST and self.registry.is_available(s)), None)
                if source is None:
                    continue
                spec = SearchSpec(source=source, query=strategy.query, perspective=question.perspective, question=number)
                if is_redundant(spec, tried, session.subject):
                    continue
                session.suggested[(source, " ".join(strategy.query.lower().split()))] = (
                    "reference_first", "an encyclopedia states what the subject is; a new paper assumes it")
                return spec
        return None

    @staticmethod
    def _line(session: DiscoverySession, item: DiscoveredItem) -> str:
        a = session.assessments[item.reference_id]
        detail = item.kind.value
        if item.is_academic:
            detail += f", {a.methodology}" + ("" if len(item.abstract) >= MIN_ABSTRACT_CHARS else ", no abstract")
        narrow = session.narrow(item)
        scope = f" NARROW ({', '.join(narrow[:3])}): not for the definition" if narrow else ""
        return (f"- [{item.reference_id}] {item.title[:85]} ({item.published[:4] or 'undated'}; {detail}) "
                f"{a.relevance:.2f}/{a.quality:.2f} Q{','.join(map(str, item.questions))}{scope}")

    async def extract_evidence(self, args: dict[str, Any], state: ReActState) -> dict[str, Any]:
        session = self.session(state)
        lines: list[str] = []
        read = 0
        extracted: list[str] = []
        for raw_id in args["reference_ids"]:
            ref_id = session.resolve(raw_id)
            item = session.pool.get(ref_id)
            if item is None:
                lines.append(f"- {raw_id}: unknown ID; use an ID returned by a search.")
                continue
            if not item.is_academic:
                read += 1
                stats = ", ".join(f"{v} {k}" for k, v in item.engagement.items())
                lines.append(f"- {ref_id}: {item.kind.value}, context only, never evidence ({stats}). {item.abstract[:160]}")
                continue
            try:
                if len(item.abstract) < MIN_ABSTRACT_CHARS:
                    raise ValueError("no abstract available")
                if item.kind == SourceKind.REFERENCE_WORK:
                    data = extract_reference_work_claims(item.abstract, item.url)
                else:
                    data = extract_reference_claims(item.abstract, item.url)
            except ValueError as exc:
                session.unusable.add(ref_id)
                lines.append(f"- {ref_id}: nothing extracted ({exc}).")
                continue
            read += 1
            session.claims[ref_id] = data
            extracted.append(ref_id)
        if not read:
            raise ValueError("No evidence extracted. " + " ".join(lines))
        await self.review(session)
        self._emit("evidence.claims_extracted", {
            "papers": [
                {
                    "reference_id": ref_id, "title": session.pool[ref_id].title[:200],
                    "claims": [
                        {"label": f"{ref_id}#{n}", "claim": c["claim"][:400], "kind": c.get("kind", "finding"),
                         "answers": sorted(session.answers.get(f"{ref_id}#{n}", ()))}
                        for n, c in enumerate(session.claims[ref_id]["claims"], 1)
                    ],
                    "limitations": len(session.claims[ref_id]["limitations"]),
                }
                for ref_id in extracted
            ],
            "not_extracted": [line[2:] for line in lines if "nothing extracted" in line or "unknown ID" in line],
        })
        relations = session.cross_source_relations()
        if relations:
            self._emit("evidence.relations_updated", {
                "relations": [r.model_dump() for r in relations],
                "supports": sum(r.relation == "supports" for r in relations),
                "contradicts": sum(r.relation == "contradicts" for r in relations),
            })
        for ref_id in extracted:
            for n, c in enumerate(session.claims[ref_id]["claims"], 1):
                found = sorted(session.answers.get(f"{ref_id}#{n}", ()))
                use = "answers " + ", ".join("the topic" if q == 0 else f"Q{q}" for q in found) if found else "answers NOTHING asked"
                lines.append(f"- {ref_id}#{n} [{use}] {c['claim']}")
            lines += [f"  limitation: {x}" for x in session.claims[ref_id]["limitations"][:1]]
        report = self.evaluator.evaluate(session)
        self._emit_status(report)
        return {
            "summary": "Verbatim claims:\n" + "\n".join(lines), "status_text": _describe(report),
            "completion": report.model_dump(),
        }

    # ------------------------------------------------------------------ finishing
    async def final_check(self, state: ReActState, final: dict[str, Any]) -> str | None:
        """Why the agent should not stop yet, or None when stopping is justified. Changes no evidence."""
        session = self.session(state)
        await self.review(session)
        remaining = session.without(final.get("irrelevant_ids"))
        report = self.evaluator.evaluate(remaining)
        self._emit("research.completion_check", {
            "accepted": report.status != "continue", "status": report.status, "gaps": report.gaps,
            "criteria": report.criteria,
        })
        if report.status != "continue":
            return None
        dropped = sorted(set(session.claims) - set(remaining.claims))
        note = "" if session.claims else "No evidence has been extracted yet.\n"
        if dropped:
            note = f"Without the papers you call irrelevant ({', '.join(dropped)}), this is what remains:\n"
        return note + _describe(report)

    async def build_brief(self, state: ReActState, final: dict[str, Any]) -> tuple[ResearchBrief, DiscoveryReport]:
        """Assemble the brief from extracted evidence. ``final`` contributes judgements about it, never facts."""
        session = self.session(state).without(final.get("irrelevant_ids"))
        if not session.claims:
            # The run stopped before extraction (iteration or time limit): read the best records that were found.
            for item in session.unread_candidates():
                try:
                    extract = (extract_reference_work_claims if item.kind == SourceKind.REFERENCE_WORK
                               else extract_reference_claims)
                    session.claims[item.reference_id] = extract(item.abstract, item.url)
                except ValueError:
                    continue
                if len(session.claims) == 3:
                    break
        if not session.claims:
            raise ValueError("no academic source with a usable abstract was found")
        await self.review(session)

        on_topic = {i.reference_id for i in session.sources_answering(0)}
        useful = {i.reference_id for i in session.sources_answering()}
        ranked = sorted(
            useful or session.claims, key=lambda i: (i in on_topic, session.rank(session.pool[i]), i), reverse=True
        )
        asked = session.resolve(str(final.get("primary_reference_id") or ""))
        best = max((i for i in ranked if i in on_topic or not on_topic), key=lambda i: session.main_paper_rank(session.pool[i]))
        primary = asked if asked in (on_topic or ranked) else best
        # Strongest evidence first: the brief holds at most 5 sources and 8 claims. Claims that answer nothing are left
        # out, because the script would otherwise be written about them.
        labelled = session.labelled_claims()
        ordered = {}
        for i in [primary, *(i for i in ranked if i != primary)]:
            claims = [
                {**c, "answers": sorted(session.answers.get(label, ()))} for label, c in labelled.items()
                if label.rpartition("#")[0] == i and (session.answers.get(label) or not useful)
            ]
            claims.sort(key=lambda c: 0 not in c["answers"])
            ordered[i] = {**session.claims[i], "claims": claims}
        groups = independent_groups(session.pool[i] for i in ordered)
        references = [_as_reference(session, i, groups) for i in session.pool.values() if i.is_academic]
        view = state.model_copy(update={"artifacts": {
            "references": references,
            "fetched_refs": {r["reference_id"]: r for r in references if r["reference_id"] in ordered},
            "ref_claims": ordered,
            "relevance": {i: {"score": a.relevance} for i, a in session.assessments.items()},
        }})
        brief = build_reference_brief(state.task, view, primary, link_by_wording=False)
        assert brief.evidence_graph is not None
        graph = EvidenceGraph(brief.evidence_graph)
        for n, item in enumerate(i for i in session.pool.values() if not i.is_academic):
            graph.add_node(EvidenceNode(
                id=f"ctx:{n}", node_type=EvidenceNodeType.CONTEXT, text=f"{item.title}. {item.abstract}".strip(". "),
                source_url=item.url, metadata={"kind": item.kind.value, "published": item.published, **item.engagement},
            ))
        disagreements = []
        for link in session.cross_source_relations():
            a, b = labelled[link.a], labelled[link.b]
            contradicts = link.relation == "contradicts"
            graph.link_claims(a, b, EvidenceRelation.CONTRADICTS if contradicts else EvidenceRelation.CORROBORATES, link.point)
            if contradicts:
                disagreements.append(f"Sources disagree: \"{a['claim'][:170]}\" versus \"{b['claim'][:170]}\"")
        metrics = graph.refresh_metrics()
        metrics.independent_sources = len({groups[i] for i in on_topic})
        brief.evidence_metrics = metrics
        # Disagreement is uncertainty the script must be able to mention; it is stated in the sources' own words.
        brief.limitations = [*disagreements[:2], *brief.limitations][:5]

        report = self.evaluator.evaluate(session)
        checked = {"supports": set(), "contradicts": set()}
        for link in session.cross_source_relations(on_topic=True):
            checked[link.relation] |= {link.a, link.b}
        brief.confidence, brief.confidence_reasons = evidence_confidence(
            independent_sources=metrics.independent_sources,
            corroborated=len(checked["supports"]), contradicted=len(checked["contradicts"]),
            quality=max((session.assessments[i].quality for i in on_topic), default=0.0),
            coverage=report.question_coverage, critical_view=report.criteria["critical_view_sought"], judged=session.judged,
        )
        return brief, self._report(session, report, graph)

    @staticmethod
    def _report(session: DiscoverySession, report: CompletionReport, graph: EvidenceGraph) -> DiscoveryReport:
        latencies: dict[str, list[float]] = {}
        for r in session.records:
            if r.latency_ms:
                latencies.setdefault(r.source, []).append(r.latency_ms)
        kinds: dict[str, int] = {}
        for item in session.pool.values():
            kinds[item.kind.value] = kinds.get(item.kind.value, 0) + 1
        quoted = [c["evidence"] in session.pool[i].abstract for i, d in session.claims.items() for c in d["claims"]]
        relations = [e.relation for e in graph.data.edges]  # Claim-to-claim edges are stored in both directions.
        sources, claims, relation_records = _evidence_records(session)
        return DiscoveryReport(
            questions=session.questions, completion=report, searches=session.records,
            source_latency_ms={k: round(sum(v) / len(v), 1) for k, v in latencies.items()}, items_by_kind=kinds,
            retraction_unchecked=sorted(i.doi for i in session.pool.values() if i.doi in session.retraction_unchecked),
            provenance_rate=round(sum(quoted) / len(quoted), 2) if quoted else 1.0,
            contradictions=relations.count(EvidenceRelation.CONTRADICTS) // 2,
            corroborations=relations.count(EvidenceRelation.CORROBORATES) // 2,
            sources=sources, claims=claims, relations=relation_records, plan=session.plan,
            rejected_results=session.rejected[:60],
        )


def _evidence_records(session: DiscoverySession) -> tuple[list[SourceRecord], list[ClaimRecord], list[RelationRecord]]:
    """The run's whole evidence base, as judged, for inspection after the brief has been cut to its limits."""
    counted = session.cross_source_relations()
    counted_pairs = {frozenset((r.a, r.b)) for r in counted}
    supporting: dict[str, list[str]] = {}
    opposing: dict[str, list[str]] = {}
    for r in counted:
        target = supporting if r.relation == "supports" else opposing
        target.setdefault(r.a, []).append(r.b)
        target.setdefault(r.b, []).append(r.a)
    groups = independent_groups(session.pool[i] for i in session.claims if i in session.pool)
    summarised = may_summarise(session.pool[i] for i in session.claims if i in session.pool)
    labelled = session.labelled_claims()

    sources = []
    for item in session.pool.values():
        rid = item.reference_id
        if not item.is_academic:
            read = "context_only"
        elif rid in session.claims:
            read = "extracted"
        elif rid in session.unusable:
            read = "unusable"
        else:
            read = "unread"
        method = session.assessments[rid].methodology
        if _OVERVIEW.search(item.title) and not _POLL.search(item.title):
            method = "review"
        sources.append(SourceRecord(
            reference_id=rid, provider=item.provider, kind=item.kind, title=item.title, url=item.url,
            authors=item.authors[:20], published=item.published, venue=item.venue, doi=item.doi,
            source_ids=item.source_ids, has_abstract=len(item.abstract) >= MIN_ABSTRACT_CHARS, questions=item.questions,
            assessment=session.assessments[rid], relevance_judged_by="model" if rid in session.fit else "wording",
            read_status=read, independence_group=groups.get(rid), may_summarise=summarised.get(rid, []),
            limitations=list(session.claims.get(rid, {}).get("limitations", []))[:5],
            access=("metadata_only" if len(item.abstract) < MIN_ABSTRACT_CHARS
                    else "reference_lead" if item.kind == SourceKind.REFERENCE_WORK else "abstract_only"),
            primary_or_secondary=(
                "secondary" if item.kind == SourceKind.REFERENCE_WORK or "review" in method or "meta-analysis" in method
                else "primary" if method != "not stated" else "unknown"
            ),
            extracted_claim_ids=[label for label in labelled if label.rpartition("#")[0] == rid],
        ))

    claims = []
    for label, c in labelled.items():
        rid = label.rpartition("#")[0]
        passage = c.get("evidence") or c["claim"]
        answers = sorted(session.answers.get(label, ()))
        if label in opposing:
            verification = "contested"
        elif label in supporting:
            verification = "independently_corroborated"
        elif not answers:
            verification = "unverified"
        elif not session.judged:
            verification = "not_evaluated"
        else:
            verification = "single_source_support"
        assessments = [
            ClaimAssessment(question=q, relevance=rel, reason=why, judged_by=by)  # type: ignore[arg-type]
            for (lab, q), (rel, why, by) in sorted(session.judgements.items(), key=lambda kv: kv[0][1]) if lab == label
        ]
        claims.append(ClaimRecord(
            label=label, reference_id=rid, claim=c["claim"], passage=passage,
            passage_verbatim=passage in session.pool[rid].abstract, kind=c.get("kind", "finding"),
            answers=answers, stance=session.stance.get(label) if session.judged else None,
            verification=verification, supporting=supporting.get(label, []), opposing=opposing.get(label, []),
            assessments=assessments,
            strength=claim_strength(c.get("kind", "finding"), session.pool[rid], session.assessments[rid].methodology),
        ))

    relations = []
    for r in session.relations:
        a, b = r.a.rpartition("#")[0], r.b.rpartition("#")[0]
        relations.append(RelationRecord(
            a=r.a, b=r.b, relation=r.relation, point=r.point, counted=frozenset((r.a, r.b)) in counted_pairs,
            shared_origin=a == b or (a in groups and groups.get(a) == groups.get(b)),
        ))
    return sources, claims, relations


def _as_reference(session: DiscoverySession, item: DiscoveredItem, groups: dict[str, int]) -> dict[str, Any]:
    """The dict shape that build_reference_brief and EvidenceGraph.from_artifacts already use."""
    a = session.assessments[item.reference_id]
    return {
        "reference_id": item.reference_id, "url": item.url, "title": item.title, "abstract": item.abstract,
        "published": item.published, "authors": item.authors, "categories": item.categories,
        "venue": item.venue or f"a {item.kind.value.replace('_', ' ')} source", "cited_by_count": item.cited_by_count or 0,
        "provenance": {
            "kind": item.kind.value, "doi": item.doi, "venue": item.venue, "source_ids": item.source_ids,
            "cited_by_count": item.cited_by_count, "quality": a.quality, "credibility": a.credibility,
            "methodology": a.methodology, "evidence_strength": a.evidence_strength, "recency": a.recency,
            "independence_group": groups.get(item.reference_id),
        },
    }


def _describe(report: CompletionReport) -> str:
    """Compact, and first in every observation, so truncation never hides it."""
    topic = "answered" if report.criteria["topic_answered"] else "NOT answered"
    lines = [f"RESEARCH STATUS: {report.status}. Topic: {topic}, by {report.independent_sources} independent source(s); "
             f"questions covered: {report.question_coverage:.0%}."]
    for number, labels in report.answered_by.items():
        lines.append(("Topic" if number == "0" else f"Q{number}") + " answered by: " + ", ".join(labels[:6]))
    if report.agreements:
        lines.append("Independent sources agree: " + "; ".join(x[:260] for x in report.agreements[:4]))
    if report.conflicts:
        lines.append("Sources contradict each other: " + "; ".join(x[:260] for x in report.conflicts[:4]))
    if report.gaps:
        lines.append("Gaps: " + "; ".join(g[:220] for g in report.gaps))
    if report.next_actions:
        lines.append("Useful next: " + " | ".join(report.next_actions))
    elif report.status == "saturated" and report.saturation_reason == "strategies_exhausted":
        lines.append("Saturated: the planner's search strategies for the open questions are used up. That does not "
                     "mean the questions cannot be answered. Try one materially different concept of your own, or "
                     "finish and keep the gaps in mind.")
    elif report.status == "saturated" and report.saturation_reason == "evidence_insufficient":
        lines.append("Saturated: several different strategies on several sources found no answering evidence. "
                     "Finish and report the open questions as insufficiently evidenced.")
    elif report.status == "saturated":
        reason = (report.saturation_reason or "").replace("_", " ")
        lines.append(f"Saturated ({reason}). More searching is unlikely to help. Finish and keep the gaps in mind.")
    else:
        lines.append("All criteria are met. Finish.")
    return "\n".join(lines)


def _absorb_single_source_results(session: DiscoverySession, state: ReActState) -> None:
    """Bring results of search_arxiv / search_references into the session, so every tool feeds one brief."""
    for paper in [*(state.artifacts.get("papers") or []), *state.artifacts.get("fetched", {}).values()]:
        item = arxiv_item(paper)
        if session.resolve(item.reference_id) not in session.pool:
            session.add(item.model_copy(update={"questions": [1]}), state.task, trusted=True)
    for work in [*(state.artifacts.get("references") or []), *state.artifacts.get("fetched_refs", {}).values()]:
        if session.resolve(work["reference_id"]) not in session.pool:
            session.add(openalex_item(work).model_copy(update={"questions": [1]}), state.task, trusted=True)
    for arxiv_id, data in state.artifacts.get("claims", {}).items():
        kept = session.resolve("arxiv:" + re.sub(r"v\d+$", "", arxiv_id))
        if kept in session.pool:
            session.claims.setdefault(kept, data)
    for ref_id in list(session.claims):
        kept = session.resolve(ref_id)
        if kept != ref_id:
            data = session.claims.pop(ref_id)
            session.claims.setdefault(kept, data)
