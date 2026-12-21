"""What to ask, where to look next, and when to stop."""

import re
from typing import TYPE_CHECKING

from app.agent.audience_intelligence import classify_pillar
from app.agent.discovery.analysis import independent_groups
from app.agent.discovery.models import CompletionReport, Perspective, ResearchQuestion, SearchSpec
from app.agent.discovery.sources import SourceRegistry
from app.agent.reference_sources import TOPIC_STOPWORDS, match_evergreen
from app.schemas import ContentPillar

if TYPE_CHECKING:
    from app.agent.discovery.session import DiscoverySession

# Best source first. Nothing is searched "just because it exists": the list is walked only while a gap remains.
_AI: dict[Perspective, tuple[str, ...]] = {
    "evidence": ("arxiv", "openalex", "semantic_scholar", "crossref"),
    "critical": ("semantic_scholar", "openalex", "arxiv", "crossref"),
    "practical": ("github", "hackernews"),
    "human": ("hackernews", "openalex"),
}
_SCIENCE: dict[Perspective, tuple[str, ...]] = {
    "evidence": ("openalex", "semantic_scholar", "crossref", "arxiv"),
    "critical": ("semantic_scholar", "openalex", "crossref"),
    "practical": ("openalex", "crossref"),
    "human": ("openalex", "semantic_scholar"),
}
_PSYCHOLOGY = {**_SCIENCE, "evidence": ("openalex", "semantic_scholar", "crossref")}

_QUERY_STOPWORDS = {*TOPIC_STOPWORDS, "the", "and", "for", "are", "was", "how", "why", "who", "can", "not", "you", "our",
                    "its", "has", "actually", "matter", "long", "take", "show", "evidence", "known", "used", "being",
                    "been", "found", "like", "limits", "contradicts", "claims", "practice", "were", "did", "but", "also"}
_CRITICAL_WORDS = re.compile(r"limit|critic|contradict|replicat|against", re.I)


def topic_pillar(task: str) -> ContentPillar:
    known = match_evergreen(task)
    return known["pillar"] if known else classify_pillar(task)


def keywords(text: str, limit: int = 6) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    return [w for w in dict.fromkeys(words) if w not in _QUERY_STOPWORDS][:limit]


def is_redundant(spec: SearchSpec, done: list[SearchSpec]) -> bool:
    """Same source and practically the same keywords, whatever their order."""
    words = set(re.findall(r"\w+", spec.query.lower()))
    for other in done:
        others = set(re.findall(r"\w+", other.query.lower()))
        if other.source == spec.source and len(words & others) / max(1, len(words | others)) >= 0.8:
            return True
    return False


class QueryPlanner:
    def __init__(self, registry: SourceRegistry) -> None:
        self.registry = registry

    @staticmethod
    def default_questions(task: str) -> list[ResearchQuestion]:
        """Used when the agent states no questions of its own."""
        topic = " ".join(keywords(match_evergreen(task)["query"] if _has_query(task) else task)) or task
        questions = [
            ResearchQuestion(text=f"What has been found about {topic}?"[:200], perspective="evidence"),
            ResearchQuestion(text=f"What limits or contradicts claims about {topic}?"[:200], perspective="critical"),
        ]
        if topic_pillar(task) == ContentPillar.AI_TECHNOLOGY_FUTURE:
            questions.append(ResearchQuestion(text=f"Where is {topic} used in practice?"[:200], perspective="practical"))
        return questions

    def _is_last_resort(self, name: str) -> bool:
        source = self.registry.get(name)
        return source is not None and source.last_resort

    def suggest(self, session: "DiscoverySession", open_questions: list[int], limit: int = 3) -> list[SearchSpec]:
        """The next untried, available source for each open question."""
        order = {
            ContentPillar.AI_TECHNOLOGY_FUTURE: _AI, ContentPillar.PSYCHOLOGY_DISCIPLINE: _PSYCHOLOGY,
        }.get(topic_pillar(session.task), _SCIENCE)
        suggestions: list[SearchSpec] = []
        for number in open_questions:
            question = session.questions[number - 1]
            # The subject comes first: a question's own words ("environmental factors") do not say what it is about.
            subject = keywords(session.task, 3)
            own = [w for w in keywords(question.text, 12) if w not in subject and not _CRITICAL_WORDS.search(w)]
            if question.perspective == "critical":
                words = [*subject, *own[:1], "limitations"]
            elif question.perspective in ("practical", "human"):
                words = [*subject[:2], *own[:1]]  # GitHub and Hacker News match every word, so keep it short.
            else:
                words = [*subject, *own[:3]]
            query = " ".join(words)
            if len(query) < 2:
                continue
            for name in sorted(order[question.perspective], key=self._is_last_resort):
                spec = SearchSpec(source=name, query=query[:160], perspective=question.perspective, question=number)
                if self.registry.is_available(name) and not is_redundant(spec, session.attempted + suggestions):
                    suggestions.append(spec)
                    break
        return suggestions[:limit]


def _has_query(task: str) -> bool:
    known = match_evergreen(task)
    return bool(known and known.get("query"))


class ResearchCompletionEvaluator:
    """Research is complete when the topic is answered and cross-checked by independent evidence, not after N searches.

    What a claim answers and which claims agree comes from the session's EvidenceReview, not from shared words.

    - ``complete``: every criterion holds.
    - ``saturated``: a criterion fails, but two rounds in a row brought almost nothing new, the search budget is
      used up, or no source is answering.
    - ``continue``: a concrete next step is likely to close a gap.
    """

    MIN_INDEPENDENT_SOURCES = 2
    LOW_NOVELTY = 0.15

    def __init__(self, planner: QueryPlanner) -> None:
        self.planner = planner

    def evaluate(self, session: "DiscoverySession") -> CompletionReport:
        on_topic = session.sources_answering(0)
        independent = len(set(independent_groups(on_topic).values()))
        relations = session.cross_source_relations()
        open_questions = [
            n for n, q in enumerate(session.questions, 1)
            if not (
                session.labels_answering(n)
                # Practical and human questions may also be answered by context: code or discussions.
                or (q.perspective in ("practical", "human")
                    and any(n in i.questions and not i.is_academic for i in session.pool.values()))
            )
        ]
        criteria = {
            "topic_answered": bool(on_topic),
            "questions_covered": bool(session.questions) and not open_questions,
            "independent_evidence": independent >= self.MIN_INDEPENDENT_SOURCES,
            "cross_checked": bool(session.cross_source_relations(on_topic=True)),
            "critical_view_sought": any(r.perspective == "critical" and r.ran for r in session.records),
        }
        gaps = [] if on_topic else ["no extracted claim answers the topic itself"]
        gaps += [f"Q{n} unanswered: {session.questions[n - 1].text}" for n in open_questions]
        if not criteria["independent_evidence"]:
            gaps.append(f"only {independent} independent source(s) answer the topic; need {self.MIN_INDEPENDENT_SOURCES}")
        elif not criteria["cross_checked"]:
            gaps.append("no finding on the topic is confirmed or contradicted by a second team; look for the same result elsewhere")
        if not criteria["critical_view_sought"]:
            gaps.append("no search for limits or contradicting results has succeeded")

        # Evidence-type questions first; if none is open, look again at question 1 for independent support.
        wanted = list(open_questions)
        critical = [n for n, q in enumerate(session.questions, 1) if q.perspective == "critical"]
        if not criteria["critical_view_sought"]:
            wanted += [n for n in critical if n not in wanted]
        if not (criteria["independent_evidence"] and criteria["cross_checked"]) and 1 not in wanted and session.questions:
            wanted.append(1)

        unread = session.unread_candidates()
        if criteria["independent_evidence"] and criteria["cross_checked"]:
            unread = [i for i in unread if set(i.questions) & set(open_questions)]
        actions = []
        if unread:
            actions.append("extract_evidence " + str([i.reference_id for i in unread[:4]]))
        sources_up = [n for n in self.planner.registry.names() if self.planner.registry.is_available(n)]
        if session.searches_left > 0 and sources_up and not self._diminishing(session):
            searches = self.planner.suggest(session, wanted)
            actions += [f"discover {s.source}: '{s.query}' ({s.perspective}, question {s.question})" for s in searches]
            if not actions:
                # The planner only recombines the topic's own words; better terms have to come from the agent.
                actions.append(f"discover with other terms (technical names, synonyms) on {', '.join(sources_up)}")

        if all(criteria.values()):
            status, actions = "complete", []
        else:
            status = "continue" if actions else "saturated"
        ran = [r for r in session.records if r.ran]
        returned = sum(r.returned for r in ran)
        return CompletionReport(
            status=status, criteria=criteria, gaps=gaps, next_actions=actions,
            question_coverage=round(1 - len(open_questions) / max(1, len(session.questions)), 2),
            independent_sources=independent,
            source_diversity=len({p for i in session.sources_answering() for p in i.source_ids}),
            duplicate_rate=round(sum(r.duplicates for r in ran) / returned, 2) if returned else 0.0,
            last_round_novelty=self._novelty(session, session.round),
            answered_by={str(n): found for n in range(len(session.questions) + 1) if (found := session.labels_answering(n))},
            agreements=[f"{r.a} and {r.b}: {r.point}" for r in relations if r.relation == "supports"],
            conflicts=[f"{r.a} and {r.b}: {r.point}" for r in relations if r.relation == "contradicts"],
            judged_by="model" if session.judged else "wording",
        )

    @staticmethod
    def _novelty(session: "DiscoverySession", round_number: int) -> float | None:
        """Share of returned records that were new and on topic; None when nothing answered."""
        ran = [r for r in session.records if r.round == round_number and r.ran]
        if not ran:
            return None
        return round(sum(r.new_items for r in ran) / max(1, sum(r.returned for r in ran)), 2)

    def _diminishing(self, session: "DiscoverySession") -> bool:
        """Two rounds in a row that answered but brought almost nothing new."""
        if session.round < 2:
            return False
        recent = [self._novelty(session, n) for n in (session.round - 1, session.round)]
        return all(n is not None and n <= self.LOW_NOVELTY for n in recent)
