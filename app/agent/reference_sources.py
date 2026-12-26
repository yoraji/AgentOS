import asyncio
import re
from typing import Any

import httpx

from app.agent.audience_intelligence import AudienceIntelligence, classify_pillar
from app.agent.evidence_graph import EvidenceGraph, evidence_confidence
from app.agent.react.state import ReActState
from app.schemas import ContentPillar, ResearchBrief, ResearchSource, VerifiedClaim

OPENALEX_API = "https://api.openalex.org/works"

EVERGREEN_TOPICS: list[dict[str, Any]] = [
    {
        "topic": "Why do we procrastinate on things that matter?",
        "phrases": ["procrastinat"],
        "pillar": ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "query": "procrastination temporal motivation meta-analysis",
        "doi": "10.1037/0033-2909.133.1.65",
        "hook": "Why does your brain avoid hard tasks even when you care?",
        "attribution": "Psychologists who study motivation found",
        "takeaway": "Make the first step tiny and immediate: shrink the task until starting feels easier than avoiding it.",
        "short_takeaway": "Shrink the first step until starting feels easier than avoiding it.",
        "angles": [
            "Procrastination as short-term emotion relief, not laziness",
            "Why deadlines change what feels urgent",
            "One tiny starting ritual that lowers the friction to begin",
        ],
    },
    {
        "topic": "How if-then plans beat willpower",
        "phrases": ["implementation intention", "if-then plan"],
        "pillar": ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "query": "implementation intentions goal achievement",
        "doi": "10.1037/0003-066X.54.7.493",
        "hook": "Why an if-then plan works better than raw willpower",
        "attribution": "Decades of psychology experiments on implementation intentions show",
        "takeaway": "Replace 'I will try to focus' with a specific cue: when the moment comes, open your notes and write one sentence.",
        "short_takeaway": "Use an if-then plan: decide your exact cue to open your notes.",
        "angles": [
            "Why vague goals fail when motivation dips",
            "How if-then plans hand control to environmental cues",
            "Writing one implementation intention for tomorrow morning",
        ],
    },
    {
        "topic": "How long does it really take to build a habit?",
        "phrases": ["habit"],
        "pillar": ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "query": "habit formation real world automaticity",
        "doi": "10.1002/ejsp.674",
        "hook": "Why missing one day does not ruin a new habit",
        "attribution": "Researchers tracking daily habits in the real world found",
        "takeaway": "Miss one day without quitting: long-term consistency matters more than a perfect streak.",
        "short_takeaway": "Miss one day without quitting; long-term consistency matters most.",
        "angles": [
            "Where the 21-day habit myth came from",
            "Why automaticity grows along a curve, not a switch",
            "How to recover after missing a single day",
        ],
    },
    {
        "topic": "Why task-switching leaves attention residue",
        "phrases": ["attention residue"],
        "pillar": ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "query": "attention residue task switching Leroy",
        "hook": "Your brain keeps a tab open after every switch",
        "attribution": "Organizational psychology research on attention residue found",
        "takeaway": "Close one loop before opening another: write a two-line checkpoint before switching tasks.",
        "short_takeaway": "Write a two-line checkpoint before switching tasks.",
        "angles": [
            "Why checking one message costs more than a few seconds",
            "What attention residue does to deep work",
            "A two-line shutdown ritual between tasks",
        ],
    },
    {
        "topic": "Why spaced repetition beats cramming",
        "phrases": ["spaced repetition", "spaced practice", "distributed practice", "spacing effect", "cramming"],
        "pillar": ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "query": "distributed practice verbal recall quantitative synthesis",
        "doi": "10.1037/0033-2909.132.3.354",
        "hook": "Why cramming feels productive but fades by morning",
        "attribution": "Memory researchers comparing study schedules found",
        "takeaway": "Review material just as it starts to fade instead of rereading it ten times in one night.",
        "short_takeaway": "Review just as memories fade instead of cramming in one night.",
        "angles": [
            "Why rereading creates an illusion of competence",
            "How spacing forces effortful retrieval",
            "A simple 1-day, 3-day, 7-day review rhythm",
        ],
    },
    {
        "topic": "What self-determination theory says about real motivation",
        "phrases": ["self-determination", "self determination", "intrinsic motivation"],
        "pillar": ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "query": "self determination theory autonomy competence relatedness",
        "doi": "10.1207/S15327965PLI1104_01",
        "hook": "Why rewards can quietly kill your motivation",
        "attribution": "Self-determination theory researchers found",
        "takeaway": "Protect autonomy, visible progress, and connection if you want motivation that lasts.",
        "short_takeaway": "Protect choice, visible progress, and connection for lasting drive.",
        "angles": [
            "The difference between intrinsic and controlled motivation",
            "When external rewards backfire",
            "Designing goals around autonomy and competence",
        ],
    },
    {
        "topic": "Why AI models forget earlier instructions",
        "phrases": ["long context", "long-context", "lost in the middle", "forget earlier"],
        "doi": "10.1162/tacl_a_00638",
        "pillar": ContentPillar.AI_TECHNOLOGY_FUTURE,
        "query": "",
        "arxiv_query": "lost in the middle long context language models",
        "hook": "Why AI forgets your instructions halfway through a chat",
        "attribution": "A study on long-context language models found",
        "takeaway": "Put critical instructions near the end of your prompt and summarize long threads often.",
        "angles": [
            "Why long context is not the same as perfect memory",
            "What lost-in-the-middle means for everyday prompts",
            "How to structure long chats so key rules survive",
        ],
    },
    {
        "topic": "How RAG helps AI answer from your own documents",
        "phrases": ["retrieval augmented", "retrieval-augmented", "rag "],
        "doi": "10.48550/arxiv.2005.11401",
        "pillar": ContentPillar.AI_TECHNOLOGY_FUTURE,
        "query": "",
        "arxiv_query": "retrieval augmented generation knowledge intensive",
        "hook": "How AI can answer from your private notes without retraining",
        "attribution": "The researchers behind retrieval-augmented generation showed",
        "takeaway": "Use retrieval when answers must come from fresh, trusted documents rather than frozen model memory.",
        "angles": [
            "Why searching before speaking reduces guesswork",
            "RAG versus fine-tuning in plain English",
            "Where retrieved answers can still go wrong",
        ],
    },
    {
        "topic": "Can AI agents really reason across multiple images?",
        "phrases": ["multimodal", "multi-image", "multiple images"],
        "pillar": ContentPillar.AI_TECHNOLOGY_FUTURE,
        "query": "",
        "arxiv_query": "multimodal agents reasoning benchmark",
        "hook": "Can AI agents really reason across multiple images?",
        "attribution": "Recent multimodal agent benchmarks show",
        "takeaway": "Test agents on your own messy tasks instead of trusting polished demos.",
        "angles": [
            "Where multimodal agents shine and where they stall",
            "Why benchmarks expose gaps that demos hide",
            "How to evaluate an AI agent before relying on it",
        ],
    },
    {
        "topic": "Why gravitational time dilation is real",
        "phrases": ["time dilation", "relativistic effects"],
        "doi": "10.12942/lrr-2003-1",
        "pillar": ContentPillar.SCIENCE_DISCOVERIES,
        "query": "gravitational time dilation general relativity GPS",
        "hook": "Time literally runs slower near heavy objects",
        "attribution": "Experiments testing general relativity confirmed",
        "takeaway": "Remember: time is not a universal metronome, and gravity shapes every ticking clock.",
        "angles": [
            "Why time is not a universal metronome",
            "How GPS proves Einstein right every day",
            "What time dilation means near a black hole",
        ],
    },
    {
        "topic": "Why we have explored so little of the deep ocean",
        "phrases": ["deep ocean", "deep sea", "deep-sea", "seafloor"],
        "doi": "10.1126/sciadv.adp8602",
        "pillar": ContentPillar.SCIENCE_DISCOVERIES,
        "query": "deep sea exploration pressure mapping ocean floor",
        "hook": "Why the deep sea is harder to explore than space",
        "attribution": "Oceanographers mapping the seafloor point out",
        "takeaway": "Remember: extreme pressure and darkness make our own deep ocean one of Earth's last frontiers.",
        "angles": [
            "What crushing pressure does to submersibles",
            "Why satellites can map the Moon more easily than our seafloor",
            "What strange life thrives without sunlight",
        ],
    },
    {
        "topic": "How neuroplasticity lets adult brains keep changing",
        "phrases": ["neuroplastic", "brain plasticity"],
        "doi": "10.1155/2014/541870",
        "pillar": ContentPillar.SCIENCE_DISCOVERIES,
        "query": "adult neuroplasticity brain plasticity learning review",
        "hook": "Can your adult brain really rewire itself?",
        "attribution": "Neuroscience research on plasticity shows",
        "takeaway": "Give your brain repeated, effortful practice and enough sleep to rewire what you learn.",
        "angles": [
            "What neuroplasticity actually changes in the brain",
            "Why struggle is a signal for adaptation, not failure",
            "How sleep locks in new skills",
        ],
    },
    {
        "topic": "What quantum entanglement can and cannot do",
        "phrases": ["entanglement"],
        "doi": "10.1103/revmodphys.81.865",
        "pillar": ContentPillar.SCIENCE_DISCOVERIES,
        "query": "quantum entanglement Bell inequality no communication",
        "hook": "Can quantum entanglement send messages faster than light?",
        "attribution": "Bell-test experiments verified",
        "takeaway": "Remember: entanglement links measurements, not messages, so the speed of light still holds.",
        "angles": [
            "Why entanglement baffled Einstein",
            "What Bell tests actually proved",
            "Why entanglement cannot beat the speed of light",
        ],
    },
]

# What a study found...
FINDING_PATTERN = re.compile(
    r"\b(?:(?:we|i|researchers|results?|findings|analys[ie]s|data|evidence|research|studies|experiments?)\b[^.]{0,40}"
    r"\b(?:find|found|show|shows|showed|reveals?|revealed|suggests?|indicates?|indicated|demonstrates?|demonstrated|confirm(?:s|ed)?|observed?)"
    r"|increas(?:es|ed)|decreas(?:es|ed)|degrades?|improv(?:es|ed)|outperform\w*|associated with|predictors? of|did not|ranged from"
    r"|(?:more|less|fewer|higher|lower|better|worse|faster|slower)\b[^.]{0,60}\bthan|per\s?cent|effect size|generally accepted|state-of-the-art on)\b"
    r"|\d%",
    re.I,
)
# ...as opposed to what it set out to do, which tells a viewer nothing.
AIM_PATTERN = re.compile(
    r"^(?:to|in order to) (?:investigate|determine|examine|assess|explore|test|quantify|understand|evaluate|summari[sz]e)\b"
    r"|\bwe (?:suggest|recommend) (?!that\b)|\bwe (?:attempt|aim|seek|sought) to\b"
    r"|\bwe (?:also |finally |then )?(?:discuss|explore|analy[sz]e|compare|investigate|review|propose|present|introduce|develop|advocate|summari[sz]e)\b"
    r"|\bthis (?:paper|article|review|study) (?:reviews|examines|discusses|provides|calculates|constructs|investigates|aims|explores|proposes|presents)\b"
    r"|\b(?:was|were|is|are|be) (?:examined|reviewed|discussed|explained|conducted|investigated|proposed|assessed)\b"
    r"|\bperformed an? |\bfuture (?:research|work)\b|^(?:purpose|objectives?|aims?|background|copyright)\b",
    re.I,
)

# Figure captions and descriptions of materials or participants hold numbers, but report no result.
DESCRIPTION_PATTERN = re.compile(
    r"\bstained with\b|\bscale bars?\b|\bmagnification\b|^(?:fig(?:ure|\.)?|table) ?\d"
    r"|\b(?:mean|median|average) age\b|\baged? (?:range|between|from|\d)|\b\d+ ?(?:-|–|to) ?\d+ years (?:old|of age)\b"
    r"|\b(?:participants|patients|subjects|volunteers|samples?) (?:were|was) (?:recruited|enrolled|randomi[sz]ed|collected|selected)\b",
    re.I,
)

LIMITATION_MARKERS = (
    "however", "limitation", "limited by", "further research is needed", "more research is needed",
    "remains unclear", "remains unknown", "interpreted with caution", "small sample",
    "mixed results", "do not yet", "cannot conclude", "cannot establish", "does not prove",
    "do not prove", "needs to be replicated", "generalizability", "rely on self-report",
    "relies on self-report", "self-report measures",
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", _clean(text))
    return [p.strip() for p in parts if 25 < len(p.strip()) <= 380]


def finding_strength(sentence: str) -> int:
    """Positive for a reported result, negative for a statement of aims or methods."""
    score = min(3, len(FINDING_PATTERN.findall(sentence)))
    score += 1 if score and re.search(r"\d", sentence) else 0
    return score - (3 if AIM_PATTERN.search(sentence) or DESCRIPTION_PATTERN.search(sentence) else 0)


def _topic_words(text: str) -> set[str]:
    """Crude stems, so 'agent' meets 'agentic' and 'explored' meets 'exploration'; plus acronyms ('LLM', 'RAG')."""
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in TOPIC_STOPWORDS} | _acronyms(text)


def _acronyms(text: str) -> set[str]:
    """Acronyms a short-word filter would drop: 'LLM', 'LLMs', 'RAG', and vowel-less 'llm' or 'nlp' typed in lowercase.

    Uppercase words count only when the text is not shouting, so an all-caps title does not turn into acronyms.
    """
    found = set()
    letters = re.findall(r"[A-Za-z]", text)
    if letters and sum(c.isupper() for c in letters) / len(letters) < 0.5:
        found |= {m.lower() for m in re.findall(r"\b([A-Z]{2,5})s?\b", text)}
    found |= {w for w in re.findall(r"\b[a-z]{2,4}\b", text) if not re.search(r"[aeiouy]", w)}
    return found


_INITIAL_SKIP = {"of", "the", "a", "an", "and", "for", "in", "on", "to", "with", "by", "via"}


def _initialisms(text: str) -> set[str]:
    """Initials of runs of 2-5 words, so 'Large Language Models' answers 'LLM' and 'Retrieval-Augmented Generation'
    answers 'RAG'. Only for the side being searched: as wanted words these would be noise."""
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in _INITIAL_SKIP]
    return {"".join(w[0] for w in words[i:i + n]) for n in range(2, 6) for i in range(len(words) - n + 1)}


TOPIC_STOPWORDS = (
    "what", "does", "with", "that", "this", "from", "your", "really", "have", "when", "where", "which", "about",
    "into", "them", "they", "their", "there", "make", "makes", "more", "most", "some", "than", "then", "will",
    "would", "could", "should", "help", "helps", "keep", "thing", "things", "people", "find", "recent", "latest",
    "research", "study", "studies", "paper", "papers", "explain",
)


def is_on_topic(task: str, title: str, abstract: str) -> bool:
    """Shared words are not enough ('implement', 'goal'), so catalog topics must match a defining phrase."""
    text = f"{title} {abstract}".lower()
    evergreen = match_evergreen(task)
    if evergreen:
        return any(phrase in text for phrase in evergreen["phrases"])
    wanted = _topic_words(task)
    return not wanted or len(wanted & (_topic_words(text) | _initialisms(text))) / len(wanted) >= 0.5


def filter_references(task: str, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep on-topic work, and prefer work other researchers have cited."""
    on_topic = [r for r in refs if r.get("is_canonical") or is_on_topic(task, r["title"], r["abstract"])]
    cited = [r for r in on_topic if r.get("is_canonical") or r.get("cited_by_count", 0) >= MIN_CITATIONS]
    return cited or on_topic


MIN_CITATIONS = 5


def match_evergreen(task: str) -> dict[str, Any] | None:
    low = f"{task.lower()} "
    for entry in EVERGREEN_TOPICS:
        if any(phrase in low for phrase in entry["phrases"]):
            return entry
    # One shared word ("brains", "models") is a coincidence, not the same topic.
    words = _topic_words(task)
    best = max(EVERGREEN_TOPICS, key=lambda e: len(words & _topic_words(e["topic"])))
    return best if len(words & _topic_words(best["topic"])) >= 2 else None


def is_arxiv_task(task: str) -> bool:
    low = task.lower()
    if any(k in low for k in ("arxiv", "cat:cs.", "paper", "latest ai", "recent ai", "ai research")):
        return True
    if match_evergreen(task) is not None:
        return False
    pillar = classify_pillar(task)
    return pillar == ContentPillar.AI_TECHNOLOGY_FUTURE


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions = {pos: word for word, indices in inverted.items() for pos in indices}
    return _clean(" ".join(positions[i] for i in sorted(positions)))


def _normalize_work(work: dict[str, Any]) -> dict[str, Any] | None:
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    if len(abstract) < 80:
        return None
    openalex_id = str(work.get("id", "")).rstrip("/").split("/")[-1]
    primary = work.get("primary_location") or {}
    doi = work.get("doi") or primary.get("landing_page_url") or work.get("id", "")
    source = primary.get("source") or {}
    authors = [
        a.get("author", {}).get("display_name", "")
        for a in (work.get("authorships") or [])[:4]
        if a.get("author", {}).get("display_name")
    ]
    concepts = [
        c.get("display_name", "")
        for c in (work.get("topics") or work.get("concepts") or [])[:3]
        if c.get("display_name")
    ]
    return {
        "reference_id": openalex_id or doi,
        "url": doi,
        "title": _clean(work.get("title") or work.get("display_name") or ""),
        "abstract": abstract,
        "published": (work.get("publication_date") or str(work.get("publication_year") or ""))[:10],
        "authors": authors,
        "venue": source.get("display_name") or "OpenAlex indexed publication",
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "categories": concepts,
        "is_retracted": bool(work.get("is_retracted", False)),
        "doi": work.get("doi"),
        "work_type": work.get("type"),
        "source_type": source.get("type"),
    }


RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4
MAX_BACKOFF_SECONDS = 8.0


async def get_with_retry(
    client: httpx.AsyncClient, url: str, attempts: int = MAX_ATTEMPTS, **kwargs: Any
) -> httpx.Response:
    """GET with bounded backoff on rate limits / transient failures (honors Retry-After)."""
    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            response = await client.get(url, **kwargs)
        except (httpx.TransportError, httpx.TimeoutException):
            if last:
                raise
            await asyncio.sleep(min(1.0 * 2**attempt, MAX_BACKOFF_SECONDS))
            continue
        if response.status_code not in RETRY_STATUSES or last:
            return response
        try:
            delay = float(response.headers.get("retry-after", ""))
        except ValueError:
            delay = 1.0 * 2**attempt
        if delay > MAX_BACKOFF_SECONDS:
            return response  # e.g. exhausted daily budget: waiting won't help, fail fast
        await asyncio.sleep(max(0.0, delay))
    raise RuntimeError("unreachable")


async def query_openalex(
    query: str | None,
    work_id: str | None,
    max_results: int,
    doi: str | None = None,
) -> list[dict[str, Any]]:
    headers = {"User-Agent": "AgentOs-ResearchAgent/3.0 (educational TikTok research)"}
    from app.config import get_settings

    api_key = get_settings().openalex_api_key
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        if doi:
            response = await get_with_retry(client, f"{OPENALEX_API}/https://doi.org/{doi}", headers=headers)
            if response.status_code == 200:
                normalized = _normalize_work(response.json())
                return [normalized] if normalized else []
            return []
        if work_id:
            response = await get_with_retry(client, f"{OPENALEX_API}/{work_id}", headers=headers)
            response.raise_for_status()
            normalized = _normalize_work(response.json())
            return [normalized] if normalized else []
        response = await get_with_retry(
            client,
            OPENALEX_API,
            params={"search": query, "per-page": max_results, "filter": "has_abstract:true,is_retracted:false"},
            headers=headers,
        )
        response.raise_for_status()
        works = [_normalize_work(w) for w in response.json().get("results", [])]
        return [w for w in works if w is not None]


# Text that providers put into abstracts but that states nothing: venue headers, copyright and licence lines, links.
_NOT_A_STATEMENT = re.compile(
    r"^\s*(?:(?:in\s+)?proceedings\b|copyright\b|©|\(c\)\s*\d|published by\b|this (?:article|work) is licensed\b|"
    r"https?://|doi:)", re.I,
)


def is_statement(sentence: str) -> bool:
    """False for venue headers, licence lines and author lists ("Ann Lee, Bo Chan, Cy Diaz, ...")."""
    if _NOT_A_STATEMENT.search(sentence):
        return False
    words = re.findall(r"[A-Za-z][\w'-]*", sentence)
    capitalised = sum(w[0].isupper() for w in words)
    return not (sentence.count(",") >= 3 and words and capitalised / len(words) > 0.6)


def extract_reference_claims(abstract: str, url: str) -> dict[str, Any]:
    sentences = [x for x in _split_sentences(abstract) if is_statement(x)]
    limitations = [x for x in sentences if any(m in x.lower() for m in LIMITATION_MARKERS)][:3]
    rest = [x for x in sentences if x not in limitations]
    findings = sorted((x for x in rest if finding_strength(x) > 0), key=finding_strength, reverse=True)[:3]
    kind = "finding"
    if not findings:  # Say so, rather than passing an aim or a background remark off as a result.
        kind = "background"
        findings = [x for x in rest if finding_strength(x) == 0][:2] or sentences[:1]
    if not findings:
        raise ValueError("No verifiable claim sentence found in reference abstract")
    claims = [{"claim": x, "source_url": url, "evidence": x, "kind": kind} for x in findings]
    return {"claims": claims, "limitations": limitations}


def build_reference_brief(
    task: str, state: ReActState, primary_id: str | None = None, link_by_wording: bool = True
) -> ResearchBrief:
    fetched: dict[str, dict[str, Any]] = state.artifacts.get("fetched_refs", {})
    claims_map: dict[str, dict[str, Any]] = dict(state.artifacts.get("ref_claims", {}))
    relevance_map: dict[str, dict[str, Any]] = state.artifacts.get("relevance", {})
    evergreen = match_evergreen(task)

    if primary_id is None:
        primary_id = (
            next(iter(claims_map.keys()), None)
            or next(iter(fetched.keys()), None)
            or next((r["reference_id"] for r in state.artifacts.get("references", [])), None)
        )
    if primary_id is None:
        raise ValueError("Cannot build reference ResearchBrief without a verified reference")

    primary = fetched.get(primary_id) or next(
        (p for p in state.artifacts.get("references", []) if p["reference_id"] == primary_id),
        None,
    )
    if primary is None:
        raise ValueError(f"No reference metadata available for {primary_id}")
    if primary_id not in claims_map:
        claims_map[primary_id] = extract_reference_claims(primary["abstract"], primary["url"])

    pillar = classify_pillar(f"{task} {primary['title']} {primary['abstract']}")
    claims: list[VerifiedClaim] = [VerifiedClaim(**c) for c in claims_map.get(primary_id, {}).get("claims", [])]
    limitations: list[str] = list(claims_map.get(primary_id, {}).get("limitations", []))
    sources = [
        ResearchSource(
            url=primary["url"],
            title=primary["title"].rstrip("."),
            published=primary["published"] or None,
            relevance=relevance_map.get(primary_id, {}).get("score", 0.80),
        )
    ]
    for other_id, cdata in claims_map.items():
        if other_id == primary_id or len(sources) >= 5:
            continue
        other = fetched.get(other_id) or next(
            (p for p in state.artifacts.get("references", []) if p["reference_id"] == other_id),
            None,
        )
        if other is None:
            continue
        sources.append(
            ResearchSource(
                url=other["url"],
                title=other["title"].rstrip("."),
                published=other["published"] or None,
                relevance=relevance_map.get(other_id, {}).get("score", 0.75),
            )
        )
        for c in cdata["claims"]:
            if len(claims) < 8:
                claims.append(VerifiedClaim(**c))
        for lim in cdata["limitations"]:
            if len(lim) <= 380 and len(limitations) < 5 and lim not in limitations:
                limitations.append(lim)

    if evergreen:
        short_name = evergreen["topic"].rstrip("?")
        hook = evergreen["hook"]
        angles = list(evergreen["angles"])
        takeaway_hint = evergreen["takeaway"]
    else:
        ai = AudienceIntelligence()
        short_name = primary["title"].split(":")[0].strip()
        assessment = ai.assess_offline(task, pillar_hint=pillar)
        hook = assessment.suggested_hook
        angles = [
            f"What {_clip_words(short_name, 50)} means for everyday life",
            "What the evidence actually supports versus common myths",
            "One practical way to apply this finding",
        ]
        takeaway_hint = ""

    year = (primary.get("published") or "")[:4]
    venue = primary.get("venue", "peer-reviewed research")
    rel_text = f"Grounded in {venue} ({year}), relevant to a general audience curious about {pillar.value.replace('_', ' ')}."

    title = f"{_clip_words(short_name, 58)}: What the Research Actually Shows"
    summary = primary["abstract"][:650]

    brief = ResearchBrief(
        topic=task,
        title=title[:120],
        summary=summary,
        sources=sources,
        verified_claims=claims[:8],
        limitations=limitations[:5],
        audience_relevance=rel_text,
        content_angles=angles[:3],
        suggested_hook=hook[:120],
        confidence=0.0,  # Set below, once the graph shows what is confirmed.
    )
    all_refs = {r["reference_id"]: r for r in state.artifacts.get("references", [])}
    all_refs.update(fetched)
    graph = EvidenceGraph.from_artifacts(
        fetched=all_refs,
        claims_map=claims_map,
        relevance_map=relevance_map,
        sources_retrieved=len(state.artifacts.get("references", [])),
        link_by_wording=link_by_wording,
    )
    graph.data.metrics.sources_verified = len(fetched) if fetched else (1 if primary_id in all_refs else 0)
    brief.evidence_graph = graph.data
    brief.evidence_metrics = graph.refresh_metrics()
    brief.confidence, brief.confidence_reasons = evidence_confidence(
        independent_sources=len(sources), corroborated=brief.evidence_metrics.corroborated_claims,
        contradicted=brief.evidence_metrics.contradicted_claims, judged=False,
    )
    return brief


def _clip_words(text: str, limit: int) -> str:
    """Shorten at a word boundary, so a title never ends mid-word ("self-tickle su")."""
    if len(text) <= limit:
        return text
    return text[:limit + 1].rsplit(" ", 1)[0].rstrip(" ,;:-") or text[:limit]
