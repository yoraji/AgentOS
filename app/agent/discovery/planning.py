"""What to ask, where to look next, and when to stop."""

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel

from app.agent.audience_intelligence import classify_pillar
from app.agent.discovery.analysis import independent_groups
from app.agent.discovery.domains import Domain, match_domain
from app.agent.discovery.models import (
    AnswerType,
    CompletionReport,
    Perspective,
    QuestionKind,
    ResearchPlan,
    ResearchQuestion,
    SearchSpec,
    SourceKind,
)
from app.agent.discovery.sources import SourceRegistry
from app.agent.reference_sources import TOPIC_STOPWORDS, match_evergreen
from app.schemas import ContentPillar

if TYPE_CHECKING:
    from app.agent.discovery.session import DiscoverySession

# Best source first. Nothing is searched "just because it exists": the list is walked only while a gap remains.
_AI: dict[Perspective, tuple[str, ...]] = {
    "evidence": ("arxiv", "huggingface", "openalex", "semantic_scholar", "crossref"),
    "critical": ("semantic_scholar", "openalex", "arxiv", "huggingface", "crossref"),
    "practical": ("github", "huggingface_models", "hackernews"),
    "human": ("hackernews", "openalex"),
}
# What a term means and how an established thing works is best stated by encyclopedias and textbooks, then surveys.
_REFERENCE_FIRST = ("wikipedia", "mediawiki")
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


# ---------------------------------------------------------------------------- the research plan
ALL_CRITERIA = ("topic_answered", "questions_covered", "independent_evidence", "cross_checked", "critical_view_sought",
                "beyond_reference_work")
# How much evidence a complete answer needs depends on what is asked. A definition needs no second team, but it needs
# a scholarly source beside any encyclopedia page (audit F2: one Wikipedia page completed "What is an LLM?"); whether
# something is true needs independent teams that confirm it and a search for counter-evidence.
REQUIRED_CRITERIA: dict[AnswerType, tuple[str, ...]] = {
    "definition": ("topic_answered", "questions_covered", "beyond_reference_work"),
    "explanation": ("topic_answered", "questions_covered", "independent_evidence", "critical_view_sought",
                    "beyond_reference_work"),
    "empirical": ALL_CRITERIA,
    "open": ALL_CRITERIA,
}
_DEFINITION = re.compile(r"^\s*(?:what\s+(?:is|are)\s+(?:an?\s+|the\s+)?|define\s+|definition\s+of\s+|explain\s+what\s+)", re.I)
_EXPLANATION = re.compile(r"^\s*(?:why|how|what\s+(?:causes|makes|happens|drives|explains)|explain\b)", re.I)
_EMPIRICAL = re.compile(
    r"^\s*(?:does|do|did|is|are|can|could|will|would|should|has|have)\b|\b(?:effect of|affect|impact|improve|reduce|"
    r"increase|cause|linked to|better than|worse than)\b", re.I,
)
# Wording that makes a "What is ..." question about whether something is true, not about what something is. Narrow on
# purpose: "causal inference", "evidence-based medicine" and "harm reduction" are subjects to define.
_CLAIM_CUES = re.compile(
    r"\bevidence\s+(?:that|for|of|on|behind)\b|\b(?:link|links|relationship|association|correlation|connection)\s+"
    r"between\b|\blinked\s+(?:to|with)\b|\bassociated\s+with\b|\bcorrelat(?:es|ed)\s+with\b"
    r"|\b(?:causes|caused|leads?\s+to|harms|harmed)\b|\bis\s+it\s+true\b", re.I,
)
_KIND_BY_PERSPECTIVE: dict[Perspective, QuestionKind] = {
    "evidence": "empirical", "critical": "limitation", "practical": "application", "human": "context",
}


def answer_type(task: str) -> AnswerType:
    """What kind of answer the question asks for, from its wording. A rule, so the plan cannot drift with the model."""
    # "What are the limitations of X?" asks for an explanation of X's limits, not for what X is.
    if _DEFINITION.search(task) and re.search(
        r"^\s*what\s+(?:is|are)\s+(?:the\s+)?(?:main\s+|key\s+|biggest\s+)?(?:limit|weakness|risk|challeng|problem|"
        r"causes?\b|reason|differen|advantage|benefit|drawback)", task, re.I):
        return "explanation"
    # "What is the evidence that X harms Y?" and "What is the link between X and Y?" ask whether a claim holds.
    if _DEFINITION.search(task) and _CLAIM_CUES.search(task):
        return "empirical"
    if _DEFINITION.search(task) and not re.search(r"\b(?:effect|impact|best|better|worse)\b", task, re.I):
        return "definition"
    if _EXPLANATION.search(task):
        return "explanation"
    if _EMPIRICAL.search(task):
        return "empirical"
    return "open"


_LIMITATION_WORDS = re.compile(r"\b(?:limit|weakness|criticis|counter|against|fail|contradict|challeng|risk)", re.I)
_APPLICATION_WORDS = re.compile(r"\b(?:appli|practical|used in|used for|where is .* used|use cases?|in practice|deploy|industry|real-world)", re.I)
# "human-machine interaction", "adoption" and "trust" are context too: a live plan made such a question required
# because only "human impact" was recognised and the leading "How do" read as a mechanism.
_CONTEXT_WORDS = re.compile(
    r"\b(?:societ|social|public|ethic|culture|people|human impact|human-(?:machine|ai|computer)|interaction|adoption|"
    r"perception|trust|attitude|workforce|jobs?\b)", re.I,
)
_TAXONOMY_WORDS = re.compile(r"\b(?:types?|kinds?|categories|families|forms|varieties|main approaches)\b", re.I)
_DEFINES = re.compile(r"\bdefin|\bmeaning of\b|\bwhat does .{1,60} mean\b", re.I)
_MECHANISM_WORDS = re.compile(r"\b(?:mechanism|cause|causing|why|how|process|works?|train|built|generat|learns?\b)", re.I)


# Kinds whose cue words must not come from the subject itself. Live run (23 Dec 2026): "Does social media negatively
# affect teen mental health?" had its three core questions made optional, because "social" in "social media" read as
# "social context". A cue counts only when the question adds it, not when it merely names the topic.
_SUBJECT_SENSITIVE = {"application", "context", "taxonomy"}


def _cue_outside_subject(pattern: re.Pattern[str], text: str, task: str) -> bool:
    subject = task.lower()
    return any(m.group(0).lower().strip() not in subject for m in pattern.finditer(text))


def question_kind(question: ResearchQuestion, task: str = "") -> QuestionKind:
    """What the question asks, from its words; the model's perspective label is only the last resort.

    The label is unreliable: a live run labelled "limitations of calibration methods" as practical. First match wins.
    A question that asks for a definition is a definition question even when it also names the mechanism ("What is the
    core definition and mechanism of X?"): reading it as a mechanism question made the plan add a second definition.
    """
    text = question.text
    for kind, pattern in (("limitation", _LIMITATION_WORDS), ("application", _APPLICATION_WORDS),
                          ("context", _CONTEXT_WORDS), ("taxonomy", _TAXONOMY_WORDS), ("definition", _DEFINES),
                          ("mechanism", _MECHANISM_WORDS), ("definition", _DEFINITION)):
        if kind in _SUBJECT_SENSITIVE and task:
            if _cue_outside_subject(pattern, text, task):
                return kind  # type: ignore[return-value]
        elif pattern.search(text):
            return kind  # type: ignore[return-value]
    if question.perspective == "critical":
        return "limitation"
    return _KIND_BY_PERSPECTIVE[question.perspective]


# Uses, social context and a field's sub-types enrich an answer, but are not required of scholarly sources.
OPTIONAL_KINDS = {"application", "context", "taxonomy"}
PURPOSE = {
    "definition": "States what the subject is: the definition a learner needs before anything else.",
    "mechanism": "Explains how the subject works or how it learns, so the definition is understood, not memorised.",
    "taxonomy": "Names the main types or families, so the learner can place examples (optional).",
    "empirical": "Establishes what has been found, with independent evidence.",
    "limitation": "Finds the known limits and failure modes, so the answer is not one-sided.",
    "application": "Shows where it is used in practice (optional; context, not evidence).",
    "context": "Covers human or social context (optional; context, not evidence).",
}


def _content_words(text: str, subject: set[str]) -> set[str]:
    return {_stem(w) for w in keywords(text, 30)} - subject - _GENERIC


def overlaps(a: ResearchQuestion, b: ResearchQuestion, subject: set[str]) -> bool:
    """Two questions ask the same thing: one plan needs only one definition, and near-identical wording is redundant."""
    if a.kind == b.kind == "definition":
        return True
    wa, wb = _content_words(a.text, subject), _content_words(b.text, subject)
    return a.kind == b.kind and bool(wa | wb) and len(wa & wb) / len(wa | wb) >= 0.6


def validate_plan(task: str, questions: list[ResearchQuestion]) -> ResearchPlan:
    """Check the agent's questions against the user's question and complete them by rule.

    The model proposes questions; these rules decide which are required and what a complete answer needs:
    - The user's question itself is always "the topic" and always required (question 0 in every report).
    - A definition needs a question that asks what the thing is; if none does, one is added.
    - Empirical and open questions need a critical question; if none exists, one is added.
    - Practical and human-context questions are optional: GitHub and Hacker News can only add context.
    """
    kind = answer_type(task)
    notes: list[str] = []
    concepts = keywords(task, 6)
    subject_words = set(keywords(task, 4))
    domain = match_domain(task)
    planned: list[ResearchQuestion] = []
    for q in questions:
        q = q.model_copy(update={"kind": question_kind(q, task)})
        twin = next((p for p in planned if overlaps(p, q, subject_words)), None)
        if twin is not None:
            notes.append(f"Dropped an overlapping question: {q.text!r} asks what {twin.text!r} already asks.")
            continue
        planned.append(q)
    subject = " ".join(keywords(task, 4)) or task
    if kind == "definition" and not any(q.kind == "definition" for q in planned):
        planned.insert(0, ResearchQuestion(
            text=f"What is {subject}, and what defines it?"[:200], perspective="evidence", kind="definition", added_by="planner",
        ))
        notes.append("Added a definition question: the plan did not ask what the subject is.")
    if kind == "definition" and not any(q.kind == "mechanism" and q.perspective in ("evidence", "critical") for q in planned):
        template = domain.mechanism_question if domain else Domain.mechanism_question
        planned.insert(1, ResearchQuestion(
            text=template.format(subject=subject)[:200], perspective="evidence", kind="mechanism", added_by="planner",
        ))
        notes.append("Added a mechanism question: defining a thing includes how it works and how it is made.")
    if domain is not None:
        notes.append(f"Domain: {domain.name}. Its sub-concepts guide searches when the obvious query finds nothing.")
    if kind in ("empirical", "open") and not any(q.perspective == "critical" for q in planned):
        planned.append(ResearchQuestion(
            text=f"What limits or contradicts the evidence about {subject}?"[:200], perspective="critical",
            kind="limitation", added_by="planner",
        ))
        notes.append("Added a critical question: claims about what is true need a search for counter-evidence.")
    if len(planned) > 5:
        # Questions the rules added always stay; the agent's last questions give way, and the plan says so.
        agents = [q for q in planned if q.added_by == "agent"]
        kept = agents[: 5 - (len(planned) - len(agents))]
        notes.append("Dropped (at most 5 questions): " + "; ".join(q.text for q in agents[len(kept):]))
        planned = [q for q in planned if q.added_by == "planner" or q in kept]
    for n, q in enumerate(planned):
        # Uses, social context and sub-types enrich an answer but cannot be required of scholarly sources.
        planned[n] = q.model_copy(update={"required": q.kind not in OPTIONAL_KINDS, "purpose": PURPOSE.get(q.kind or "", "")})
    return ResearchPlan(
        answer_type=kind, concepts=concepts, questions=planned, required_criteria=list(REQUIRED_CRITERIA[kind]), notes=notes,
    )


def topic_pillar(task: str) -> ContentPillar:
    known = match_evergreen(task)
    return known["pillar"] if known else classify_pillar(task)


def keywords(text: str, limit: int = 6) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    return [w for w in dict.fromkeys(words) if w not in _QUERY_STOPWORDS][:limit]


# Words that change the wording of a query but not what it looks for.
_GENERIC = {"major", "main", "key", "core", "common", "general", "basic", "important", "current", "modern", "specific",
            "definition", "defin", "define", "defines", "meaning", "what", "systems", "system", "real", "world"}
# Synonyms that name one concept: "limitations", "failure modes" and "major limitations" are one search idea.
_CANON = {
    **dict.fromkeys(("limitation", "limit", "failure", "mode", "weakness", "challenge", "drawback", "problem",
                     "shortcoming", "pitfall", "criticism", "fail"), "limitation"),
    **dict.fromkeys(("survey", "review", "overview", "introduction", "tutorial", "textbook", "primer"), "overview"),
    **dict.fromkeys(("application", "applied", "use", "uses", "usage", "practice", "practical", "scenario",
                     "deployment"), "application"),
    **dict.fromkeys(("mechanism", "work", "works", "working", "how"), "mechanism"),
}


def _stem(word: str) -> str:
    word = word.lower()
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def concept_key(query: str, subject: set[str] | None = None) -> str:
    """What a query looks for, without the subject's own name, filler words or synonyms. Reworded repeats share it."""
    stems = {_stem(w) for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", query)}
    subject_stems = {_stem(w) for w in (subject or set())}
    words = {_CANON.get(w, w) for w in stems - subject_stems - _GENERIC if w not in _QUERY_STOPWORDS and len(w) > 2}
    return " ".join(sorted(words)) or "(subject)"


def is_redundant(spec: SearchSpec, done: list[SearchSpec], subject: set[str] | None = None) -> bool:
    """Same source and practically the same keywords whatever their order, or (given the subject) the same concept.

    "machine learning major limitations" after "machine learning limitations failure modes" on one source is a repeat:
    rewording one idea found nothing new three times in a live run.
    """
    words = set(re.findall(r"\w+", spec.query.lower()))
    concept = concept_key(spec.query, subject) if subject is not None else None
    for other in done:
        if other.source != spec.source:
            continue
        others = set(re.findall(r"\w+", other.query.lower()))
        if len(words & others) / max(1, len(words | others)) >= 0.8:
            return True
        if concept is not None and concept == concept_key(other.query, subject):
            return True
    return False


class Strategy(BaseModel):
    """One way to look for an answer: a concept, the sources to try it on, and why it was chosen."""

    name: str  # direct, source_type, subconcept, synonym
    query: str
    sources: tuple[str, ...]
    reason: str


class QueryPlanner:
    def __init__(self, registry: SourceRegistry) -> None:
        self.registry = registry

    @staticmethod
    def default_questions(task: str) -> list[ResearchQuestion]:
        """Used when the agent states no questions of its own."""
        topic = " ".join(keywords(match_evergreen(task)["query"] if _has_query(task) else task)) or task
        if answer_type(task) == "definition":
            questions = [ResearchQuestion(text=f"What is {topic}, and what defines it?"[:200], perspective="evidence")]
        else:
            questions = [ResearchQuestion(text=f"What has been found about {topic}?"[:200], perspective="evidence")]
        questions.append(ResearchQuestion(text=f"What limits or contradicts claims about {topic}?"[:200], perspective="critical"))
        if topic_pillar(task) == ContentPillar.AI_TECHNOLOGY_FUTURE:
            questions.append(ResearchQuestion(text=f"Where is {topic} used in practice?"[:200], perspective="practical"))
        return questions

    def _is_last_resort(self, name: str) -> bool:
        source = self.registry.get(name)
        return source is not None and source.last_resort

    def _order(self, task: str) -> dict[Perspective, tuple[str, ...]]:
        return {
            ContentPillar.AI_TECHNOLOGY_FUTURE: _AI, ContentPillar.PSYCHOLOGY_DISCIPLINE: _PSYCHOLOGY,
        }.get(topic_pillar(task), _SCIENCE)

    def strategies(self, session: "DiscoverySession", number: int) -> list[Strategy]:
        """Materially different ways to search for one question, in the order they are worth trying.

        1. direct: the subject with the question's own focus.
        2. source_type: a different kind of source (encyclopedia, textbook, survey or review).
        3. subconcept: narrower concepts from the domain taxonomy (for limits: overfitting, distribution shift ...).
        4. synonym: the subject's other names.
        Each strategy is tried on another provider once before it counts as exhausted.
        """
        question = session.questions[number - 1]
        kind = question.kind or question_kind(question, session.task)
        order = self._order(session.task)
        scholarly = order["critical"] if kind == "limitation" else order["evidence"]
        reference = (*_REFERENCE_FIRST, *scholarly)
        # The subject comes first: a question's own words ("environmental factors") do not say what it is about.
        subject = keywords(session.task, 3)
        own = [w for w in keywords(question.text, 12)
               if w not in subject and not _CRITICAL_WORDS.search(w) and _stem(w) not in _GENERIC]
        domain = match_domain(session.task)
        name = " ".join(subject)
        found: list[Strategy] = []

        def add(strategy: str, words: list[str], sources: tuple[str, ...], reason: str) -> None:
            query = " ".join(dict.fromkeys(w for w in words if w))[:160]
            if len(query) >= 2:
                found.append(Strategy(name=strategy, query=query, sources=sources, reason=reason))

        if question.perspective in ("practical", "human") and kind in ("application", "context"):
            # GitHub and Hacker News match every word, so keep it short.
            add("direct", [*subject[:2], *own[:1]], order[question.perspective], "the subject with the question's focus")
        elif kind == "definition":
            add("direct", subject, reference, "an encyclopedia or textbook states what the subject is")
            add("source_type", [*subject, "survey"], ("openalex_cited", *scholarly),
                "the field's most-cited survey defines it")
        elif kind == "limitation":
            add("direct", [*subject, *own[:1], "limitations"], order["critical"], "the subject's known limits")
            add("source_type", [*subject, "challenges", "review"], ("openalex_cited", *order["critical"]),
                "a well-cited review collects the known limits")
        elif kind in ("mechanism", "taxonomy"):
            add("direct", [*subject, *own[:2]], reference, "the subject with the question's focus")
            add("source_type", [*subject, "tutorial" if kind == "mechanism" else "overview"],
                (*_REFERENCE_FIRST[::-1], "openalex_cited", *scholarly),
                "a textbook or tutorial explains how it works")
        elif answer_type(session.task) == "definition" and question.perspective == "evidence":
            add("direct", [*subject, *own[:1], "survey"], ("openalex_cited", *scholarly), "foundational overviews define a field")
        else:
            add("direct", [*subject, *own[:3]], order[question.perspective], "the subject with the question's focus")
        if domain is not None:
            facet = "limitation" if kind == "limitation" else "mechanism" if kind in ("mechanism", "taxonomy") else kind
            for concept in domain.subconcepts.get(facet or "", ()):
                words = concept.split()
                if not set(subject) & {w.lower() for w in words} and not domain.triggers.search(concept):
                    words = [*subject, *words]
                sources = order["critical"] if kind == "limitation" else scholarly
                add("subconcept", words, sources, f"a narrower {domain.name} concept: {concept}")
            for synonym in domain.synonyms:
                focus = {"limitation": "limitations", "definition": "", "mechanism": "how it works"}.get(kind or "", "")
                add("synonym", [synonym, *focus.split()], reference if kind == "definition" else scholarly,
                    f"another name for {name}: {synonym}")
        return found

    def suggest(self, session: "DiscoverySession", open_questions: list[int], limit: int = 3) -> list[SearchSpec]:
        """For each open question, the first untried strategy on an available source that has not tried it.

        A concept counts as exhausted once it has run without anything new on two sources, or twice on one; after that
        only a materially different concept is suggested. Reasons are kept in ``session.suggested``.
        """
        subject = set(keywords(session.task, 3))
        exhausted = session.exhausted_concepts()
        suggestions: list[SearchSpec] = []
        for number in open_questions:
            question = session.questions[number - 1]
            chosen = None
            for strategy in self.strategies(session, number):
                concept = concept_key(strategy.query, subject)
                if concept in exhausted:
                    continue
                for name in sorted(strategy.sources, key=self._is_last_resort):
                    spec = SearchSpec(source=name, query=strategy.query, perspective=question.perspective, question=number)
                    if self.registry.is_available(name) and not is_redundant(spec, session.attempted + suggestions, subject):
                        chosen = spec
                        session.suggested[(name, " ".join(strategy.query.lower().split()))] = (strategy.name, strategy.reason)
                        break
                if chosen:
                    break
            if chosen:
                suggestions.append(chosen)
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
        kind = answer_type(session.task)
        required = REQUIRED_CRITERIA[kind]
        on_topic = session.sources_answering(0)
        independent = len(set(independent_groups(on_topic).values()))
        relations = session.cross_source_relations()
        all_open = [
            n for n, q in enumerate(session.questions, 1)
            if not (
                session.labels_answering(n)
                # Practical and human questions may also be answered by context: code or discussions.
                or (q.perspective in ("practical", "human")
                    and any(n in i.questions and not i.is_academic for i in session.pool.values()))
            )
        ]
        open_questions = [n for n in all_open if session.questions[n - 1].required]
        criteria = {
            "topic_answered": bool(on_topic),
            "questions_covered": bool(session.questions) and not open_questions,
            "independent_evidence": independent >= self.MIN_INDEPENDENT_SOURCES,
            "cross_checked": bool(session.cross_source_relations(on_topic=True)),
            "critical_view_sought": any(r.perspective == "critical" and r.ran for r in session.records),
            "beyond_reference_work": any(i.kind != SourceKind.REFERENCE_WORK for i in on_topic),
        }
        gaps = [] if on_topic else ["no extracted claim answers the topic itself"]
        if on_topic and not criteria["beyond_reference_work"] and "beyond_reference_work" in required:
            gaps.append("only reference works (encyclopedia or textbook pages) answer the topic; "
                        "need a scholarly source that states it too")
        gaps += [f"Q{n} unanswered: {session.questions[n - 1].text}" for n in open_questions]
        if not criteria["independent_evidence"] and "independent_evidence" in required:
            gaps.append(f"only {independent} independent source(s) answer the topic; need {self.MIN_INDEPENDENT_SOURCES}")
        elif not criteria["cross_checked"] and "cross_checked" in required:
            gaps.append("no finding on the topic is confirmed or contradicted by a second team; look for the same result elsewhere")
        if not criteria["critical_view_sought"] and "critical_view_sought" in required:
            gaps.append("no search for limits or contradicting results has succeeded")

        # Evidence-type questions first; if none is open, look again at question 1 for independent support.
        wanted = list(open_questions)
        critical = [n for n, q in enumerate(session.questions, 1) if q.perspective == "critical"]
        if not criteria["critical_view_sought"]:
            wanted += [n for n in critical if n not in wanted]
        needs_question_one = not (criteria["independent_evidence"] and criteria["cross_checked"]) or (
            "beyond_reference_work" in required and not criteria["beyond_reference_work"])
        if needs_question_one and 1 not in wanted and session.questions:
            wanted.append(1)

        unread = session.unread_candidates()
        if criteria["independent_evidence"] and criteria["cross_checked"]:
            unread = [i for i in unread if set(i.questions) & set(open_questions)]
        actions = []
        if unread:
            actions.append("extract_evidence " + str([i.reference_id for i in unread[:4]]))
        sources_up = [n for n in self.planner.registry.names() if self.planner.registry.is_available(n)]
        saturation: str | None = None
        if session.searches_left <= 0:
            saturation = "budget_exhausted"
        elif not sources_up:
            saturation = "no_source_answering"
        else:
            # Low novelty alone no longer stops the search: it stops a concept, and the next strategy is a different one.
            for s in self.planner.suggest(session, wanted):
                strategy, why = session.suggested.get((s.source, " ".join(s.query.lower().split())), ("direct", ""))
                actions.append(f"discover {s.source}: '{s.query}' ({s.perspective}, question {s.question}) "
                               f"[{strategy}: {why}]")
            if not any(a.startswith("discover") for a in actions):
                saturation = self._saturation(session, open_questions or wanted)

        if all(criteria[name] for name in required):
            status, actions, saturation = "complete", [], None
        else:
            status = "continue" if actions else "saturated"
            if status == "continue":
                saturation = None
        ran = [r for r in session.records if r.ran]
        returned = sum(r.returned for r in ran)
        return CompletionReport(
            status=status, criteria=criteria, gaps=gaps, next_actions=actions,
            required_criteria=list(required), answer_type=kind,
            # Over every question, required or not, so an open optional question never shows as 100% coverage.
            question_coverage=round(1 - len(all_open) / max(1, len(session.questions)), 2),
            independent_sources=independent,
            source_diversity=len({p for i in session.sources_answering() for p in i.source_ids}),
            duplicate_rate=round(sum(r.duplicates for r in ran) / returned, 2) if returned else 0.0,
            last_round_novelty=self._novelty(session, session.round),
            answered_by={str(n): found for n in range(len(session.questions) + 1) if (found := session.labels_answering(n))},
            agreements=[f"{r.a} and {r.b}: {r.point}" for r in relations if r.relation == "supports"],
            conflicts=[f"{r.a} and {r.b}: {r.point}" for r in relations if r.relation == "contradicts"],
            judged_by="model" if session.judged else "wording",
            saturation_reason=saturation,  # type: ignore[arg-type]
            strategies_tried=self._tried(session),
        )

    #: Different concepts, on at least two sources, that must have found nothing before a question counts as
    #: unanswerable with the available sources rather than merely unsearched.
    MIN_STRATEGIES_FOR_INSUFFICIENT = 3

    def _saturation(self, session: "DiscoverySession", questions: list[int]) -> str:
        """Why searching has to stop although gaps remain. Only many materially different failed strategies make a
        question "evidence_insufficient"; running out of planner strategies is "strategies_exhausted"."""
        if self._diminishing(session) and not questions:
            return "diminishing_returns"
        for number in questions:
            ran = [r for r in session.records if r.question == number and r.ran]
            concepts, sources = {r.concept for r in ran}, {r.source for r in ran}
            if len(concepts) < self.MIN_STRATEGIES_FOR_INSUFFICIENT or len(sources) < 2:
                return "strategies_exhausted"
        return "evidence_insufficient" if questions else "strategies_exhausted"

    @staticmethod
    def _tried(session: "DiscoverySession") -> dict[str, list[str]]:
        tried: dict[str, list[str]] = {}
        for r in session.records:
            if r.status != "redundant":
                tried.setdefault(str(r.question), []).append(f"{r.strategy}: '{r.query}' on {r.source} -> "
                                                             + (f"{r.new_items} new" if r.ran else r.status))
        return tried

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
