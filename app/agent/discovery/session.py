"""The research session: what is known so far, the two ReAct tools that extend it, and the final brief."""

import asyncio
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.discovery.analysis import assess, independent_groups, is_same_work, merge_works, possible_conflict
from app.agent.discovery.judge import FIT_RELEVANCE, ClaimRelation, EvidenceJudge
from app.agent.discovery.models import (
    CompletionReport,
    DiscoveredItem,
    DiscoveryReport,
    ResearchQuestion,
    SearchRecord,
    SearchSpec,
    SourceAssessment,
)
from app.agent.discovery.planning import QueryPlanner, ResearchCompletionEvaluator, is_redundant, keywords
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
from app.agent.reference_sources import _topic_words, build_reference_brief, extract_reference_claims
from app.config import Settings
from app.schemas import EvidenceNode, EvidenceNodeType, EvidenceRelation, ResearchBrief

logger = logging.getLogger(__name__)

MAX_SEARCHES = 12  # Per research run, whatever the iteration budget.
MIN_RELEVANCE = 0.45
MIN_ABSTRACT_CHARS = 80


class DiscoverArgs(BaseModel):
    questions: list[ResearchQuestion] = Field(
        default_factory=list, max_length=5,
        description="First call: 2-4 distinct research questions, at least one 'critical' (limits, contradicting results). "
                    "Later calls: leave empty.",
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

    def rank(self, item: DiscoveredItem) -> float:
        a = self.assessments[item.reference_id]
        return a.relevance * a.quality

    def main_paper_rank(self, item: DiscoveredItem) -> tuple[bool, float]:
        """For choosing the main paper when the agent names none: one that is directly about the topic, and an overview
        before a narrow study of equal quality."""
        a = self.assessments[item.reference_id]
        return a.relevance >= FIT_RELEVANCE["direct"], a.quality + (0.15 if "review" in a.methodology else 0.0)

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

        Derived from the judgement of each claim, because a model often fails to list conflicting pairs itself."""
        found: dict[tuple[str, str], ClaimRelation] = {}
        for a in (x for x, s in self.stance.items() if s == "for"):
            for b in (x for x, s in self.stance.items() if s == "against"):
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

    @staticmethod
    def session(state: ReActState) -> DiscoverySession:
        session = state.artifacts.get("discovery")
        if session is None:
            claims = state.artifacts.setdefault("ref_claims", {})
            session = state.artifacts["discovery"] = DiscoverySession(task=state.task, claims=claims)
        _absorb_single_source_results(session, state)
        return session

    async def review(self, session: DiscoverySession) -> None:
        """Bring the evidence review up to date with the extracted claims."""
        if not session.questions:
            session.questions = self.planner.default_questions(session.task)
        claims = session.labelled_claims()
        if session.judged and set(claims) <= set(session.answers):
            return
        titles = {i.reference_id: i.title for i in session.pool.values()}
        verdict = await self.judge.review(session.task, session.questions, claims, titles)
        if verdict is None:
            session.review_by_wording()
            return
        valid = range(len(session.questions) + 1)
        # A claim keeps its first verdict: progress must not flicker because the model judged the same text again.
        # A claim the model skipped answers nothing, so silence never counts as evidence.
        given = {v.claim: {n for n in v.answers if n in valid} for v in verdict.claims}
        earlier = session.answers if session.judged else {}
        session.answers = {**{label: given.get(label, set()) for label in claims}, **earlier}
        session.stance = {**{v.claim: v.topic for v in verdict.claims}, **(session.stance if session.judged else {})}
        pairs = {frozenset((r.a, r.b)): r for r in (session.relations if session.judged else [])}
        for relation in [*session.opposing_results(), *verdict.relations]:
            pairs.setdefault(frozenset((relation.a, relation.b)), relation)
        session.relations = list(pairs.values())
        session.judged = True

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
            session.questions = parsed.questions or self.planner.default_questions(state.task)
        session.round += 1

        runnable: list[SearchSpec] = []
        for spec in parsed.searches:
            spec = spec.model_copy(update={"question": min(spec.question, len(session.questions))})
            if is_redundant(spec, session.attempted + runnable):
                session.records.append(SearchRecord(round=session.round, status="redundant", **spec.model_dump()))
            elif len(runnable) < session.searches_left:
                runnable.append(spec)
        if not runnable:
            summary = "No search was run: each one repeats an earlier search, or the search budget is used up.\n"
            return {"summary": summary, "status_text": _describe(self.evaluator.evaluate(session))}

        fresh: list[str] = []
        outcomes = await self.executor.run(runnable, session.round, parsed.max_results)
        found = [item for _, items in outcomes for item in items]
        screened, _ = await asyncio.gather(self._screen(session, found), self._check_retractions(session, found))
        for record, items in outcomes:
            for item in items:
                # With a model, a record serves the questions it was judged to fit, not the one that was searched for.
                fit, questions = (None, [record.question]) if screened is None else screened.get(item.reference_id, (None, []))
                verdict = session.add(item.model_copy(update={"questions": questions}), record.query, fit=fit)
                record.new_items += verdict == "new"
                record.duplicates += verdict == "duplicate"
                record.off_topic += verdict == "off_topic"
                if verdict == "new":
                    fresh.append(item.reference_id)
            session.records.append(record)

        if not session.judged:
            await self.review(session)  # New search terms widen the wording estimate.
        records = [r for r in session.records if r.round == session.round]
        report = self.evaluator.evaluate(session)
        if not any(r.ran for r in records):
            failures = "; ".join(f"{r.source}: {r.status} ({r.error})" for r in records)
            raise RuntimeError(f"No source answered: {failures}\n{_describe(report)}")
        lines = ["Searches:"]
        for r in records:
            outcome = f"{r.new_items} new, {r.duplicates} duplicate, {r.off_topic} off-topic" if r.ran else f"{r.status} {r.error or ''}"
            lines.append(f"- {r.source} '{r.query[:50]}': {outcome}")
        ranked = sorted((session.pool[i] for i in fresh), key=session.rank, reverse=True)
        lines.append("New, best first (relevance/quality):")
        lines += [self._line(session, item) for item in ranked[:8]]
        if not ranked:
            lines.append("- none. The terms may be wrong: use the words an expert would use in a paper title.")
        return {
            "summary": "\n".join(lines), "status_text": _describe(report),
            "new_items": len(fresh), "completion": report.model_dump(),
        }

    @staticmethod
    def _line(session: DiscoverySession, item: DiscoveredItem) -> str:
        a = session.assessments[item.reference_id]
        detail = item.kind.value
        if item.is_academic:
            detail += f", {a.methodology}" + ("" if len(item.abstract) >= MIN_ABSTRACT_CHARS else ", no abstract")
        return (f"- [{item.reference_id}] {item.title[:85]} ({item.published[:4] or 'undated'}; {detail}) "
                f"{a.relevance:.2f}/{a.quality:.2f} Q{','.join(map(str, item.questions))}")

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
        for ref_id in extracted:
            for n, c in enumerate(session.claims[ref_id]["claims"], 1):
                found = sorted(session.answers.get(f"{ref_id}#{n}", ()))
                use = "answers " + ", ".join("the topic" if q == 0 else f"Q{q}" for q in found) if found else "answers NOTHING asked"
                lines.append(f"- {ref_id}#{n} [{use}] {c['claim']}")
            lines += [f"  limitation: {x}" for x in session.claims[ref_id]["limitations"][:1]]
        report = self.evaluator.evaluate(session)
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
                    session.claims[item.reference_id] = extract_reference_claims(item.abstract, item.url)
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
        return DiscoveryReport(
            questions=session.questions, completion=report, searches=session.records,
            source_latency_ms={k: round(sum(v) / len(v), 1) for k, v in latencies.items()}, items_by_kind=kinds,
            retraction_unchecked=sorted(i.doi for i in session.pool.values() if i.doi in session.retraction_unchecked),
            provenance_rate=round(sum(quoted) / len(quoted), 2) if quoted else 1.0,
            contradictions=relations.count(EvidenceRelation.CONTRADICTS) // 2,
            corroborations=relations.count(EvidenceRelation.CORROBORATES) // 2,
        )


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
    elif report.status == "saturated":
        lines.append("More searching is unlikely to help. Finish and keep the gaps in mind.")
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
