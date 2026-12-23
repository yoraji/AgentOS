"""Signals that help TopicDiscovery pick the next reel: real curiosity, evidence depth, and repeat avoidance.

- ``wikipedia_curiosity``: rising Wikipedia reading on AI/technology articles (Wikimedia pageviews API, no key).
  Every signal carries the real numbers and a link; nothing is estimated.
- ``evidence_probe`` / ``evidence_depth``: how many cited, non-retracted OpenAlex works have every research keyword in
  their title or abstract, with the best matches. A topic with none would fail the fact check later, so discovery drops
  it before any script work. A failed probe returns None: an outage is never read as "no evidence".
- ``search_recent_preprints``: recent arXiv preprints with every keyword in the abstract.
- ``search_recent_works``: recent OpenAlex works on a subject, matched in title and abstract, with their abstracts.
- ``PastTopics``: topics already produced (``output/*``), so the same reel is not made twice.

OpenAlex and arXiv requests share the process-wide ``SOURCE_PACER`` with ResearchAgent's discovery, and successful
answers are cached on disk for ``DISCOVERY_CACHE_HOURS``, so repeated scouting stays polite and fast.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from app.agent.discovery.sources import SOURCE_PACER
from app.agent.reference_sources import OPENALEX_API, _normalize_work, get_with_retry
from app.schemas import TrendSignal

logger = logging.getLogger(__name__)

PAGEVIEWS_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews"
# The same politeness gaps ResearchAgent's discovery registry uses for these APIs (shared pacer, same names).
OPENALEX_INTERVAL_SECONDS = 1.0
ARXIV_INTERVAL_SECONDS = 3.0


def wikimedia_headers(contact: str = "") -> dict[str, str]:
    """Wikimedia's User-Agent policy asks for a way to reach the operator; WIKIMEDIA_CONTACT supplies it if set."""
    detail = f"; {contact.strip()}" if contact and contact.strip() else ""
    return {"User-Agent": f"AgentOS-TopicDiscovery/1.0 (educational content research{detail})"}


def openalex_headers() -> dict[str, str]:
    from app.config import get_settings

    headers = {"User-Agent": "AgentOS-TopicDiscovery/1.0 (educational content research)"}
    api_key = get_settings().openalex_api_key
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"  # Same scheme as reference_sources.query_openalex.
    return headers


async def pace(source: str, interval: float) -> None:
    wait = SOURCE_PACER.reserve(source, interval)
    if wait > 0:
        await asyncio.sleep(wait)


class SignalCache:
    """Successful signal lookups on disk (JSON), keyed by kind and arguments, valid for ``ttl_hours``."""

    def __init__(self, directory: Path, ttl_hours: float) -> None:
        self.directory = directory
        self.ttl_seconds = ttl_hours * 3600

    def _path(self, kind: str, key: Any) -> Path:
        digest = hashlib.sha256(json.dumps([1, kind, key], sort_keys=True).encode()).hexdigest()[:32]
        return self.directory / f"{kind}-{digest}.json"

    def get(self, kind: str, key: Any) -> Any | None:
        path = self._path(kind, key)
        try:
            if self.ttl_seconds <= 0 or time.time() - path.stat().st_mtime > self.ttl_seconds:
                return None
            return json.loads(path.read_text(encoding="utf-8"))["value"]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring unreadable signal cache entry %s: %s", path.name, exc)
            return None

    def put(self, kind: str, key: Any, value: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        path = self._path(kind, key)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"kind": kind, "key": key, "value": value}), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:  # The cache only saves requests; discovery goes on without it.
            logger.warning("Could not write signal cache: %s", exc)

# AI and technology articles whose reading is watched for a rise. Titles Wikipedia does not have are skipped.
AI_TECH_WATCHLIST: tuple[str, ...] = (
    "Large_language_model", "ChatGPT", "Generative_artificial_intelligence", "Artificial_general_intelligence",
    "Hallucination_(artificial_intelligence)", "Retrieval-augmented_generation", "Intelligent_agent",
    "Transformer_(deep_learning_architecture)", "Prompt_engineering", "Diffusion_model", "Deepfake",
    "AI_alignment", "Vibe_coding", "Quantum_computing", "Humanoid_robot", "Self-driving_car",
    "Brain–computer_interface", "Graphics_processing_unit", "Neuromorphic_computing", "Reinforcement_learning",
)
# Scans the day's most-read articles for AI/technology titles the watchlist does not know yet.
AI_TECH_TITLE = re.compile(
    r"\b(AI|A\.I\.|GPT\w*|LLMs?|[Aa]rtificial intelligence|[Mm]achine learning|[Dd]eep learning|[Nn]eural|"
    r"[Rr]obot\w*|[Qq]uantum|[Cc]hatbot|OpenAI|Anthropic|Claude|Gemini|DeepSeek|Nvidia|[Dd]eepfake|"
    r"[Ss]emiconductor|[Cc]omputing|[Ss]upercomputer|[Cc]yber\w*)\b"
)
MIN_DAILY_VIEWS = 500  # Below this a "rise" is noise.
MIN_GROWTH_PCT = 20.0
# Live (23 Dec 2026): four requests at once drew HTTP 429 from the pageviews API, and one every 0.25 s still did
# after 17 articles. One at a time, half a second apart; answers are cached for the day.
WIKIMEDIA_PAUSE_SECONDS = 0.5


class RateLimitedError(Exception):
    """Wikimedia asked us to slow down: stop asking for the rest of this discovery."""


def _title(article: str) -> str:
    return article.replace("_", " ")


def _wiki_url(article: str) -> str:
    return f"https://en.wikipedia.org/wiki/{quote(article)}"


def pageview_growth(daily: list[int]) -> tuple[float, float] | None:
    """(average views a day over the last 7 days, growth in % against the 28 days before). None if too little data."""
    if len(daily) < 14:
        return None
    recent, before = daily[-7:], daily[:-7][-28:]
    base = sum(before) / len(before)
    avg7 = sum(recent) / len(recent)
    if base <= 0:
        return None
    return avg7, (avg7 / base - 1.0) * 100.0


async def _article_daily(client: httpx.AsyncClient, article: str, end: date, headers: dict[str, str]) -> list[int]:
    start = end - timedelta(days=34)
    url = (f"{PAGEVIEWS_API}/per-article/en.wikipedia/all-access/user/{quote(article, safe='')}/daily/"
           f"{start:%Y%m%d}/{end:%Y%m%d}")
    response = await get_with_retry(client, url, headers=headers)
    if response.status_code == 404:
        return []  # No such article, or no data yet.
    if response.status_code == 429:
        raise RateLimitedError(article)
    response.raise_for_status()
    return [int(item.get("views", 0)) for item in response.json().get("items", [])]


async def _top_ai_titles(client: httpx.AsyncClient, day: date, headers: dict[str, str]) -> list[str]:
    url = f"{PAGEVIEWS_API}/top/en.wikipedia/all-access/{day:%Y/%m/%d}"
    response = await get_with_retry(client, url, headers=headers)
    response.raise_for_status()
    articles = (response.json().get("items") or [{}])[0].get("articles", [])
    # Titles with a colon are project or special pages ("Wikipedia:...", "Special:Search"), not topics.
    return [a["article"] for a in articles
            if ":" not in a.get("article", ":") and AI_TECH_TITLE.search(_title(a["article"]))][:10]


async def wikipedia_curiosity(
    limit: int = 6, today: date | None = None, cache: SignalCache | None = None, contact: str = "",
) -> list[TrendSignal]:
    """AI/technology articles people are reading more than usual, as trend signals with real numbers.

    Data for a day appears about a day later, so the window ends yesterday. Each article's series for that day is
    cached, so a second discovery the same day sends no request for it. A source failure returns what was found.
    """
    end = (today or datetime.now(timezone.utc).date()) - timedelta(days=1)
    captured = datetime.now(timezone.utc).isoformat()
    headers = wikimedia_headers(contact)
    signals: list[TrendSignal] = []
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        articles = list(AI_TECH_WATCHLIST)
        top = cache.get("wiki_top", f"{end:%Y%m%d}") if cache else None
        if top is None:
            try:
                top = await _top_ai_titles(client, end, headers)
                if cache:
                    cache.put("wiki_top", f"{end:%Y%m%d}", top)
            except Exception as exc:  # noqa: BLE001 - the watchlist still works without the day's top list
                logger.info("Wikipedia top list unavailable: %s", exc)
                top = []
        # The day's most-read AI titles go first: if Wikimedia rate-limits us part way, the fixed watchlist's tail is
        # lost, not today's news (live, 23 Dec 2026: "Signs of AI writing", +317%, was among the 4 skipped of 24).
        articles = top + [a for a in articles if a not in top]
        requested = 0
        for index, article in enumerate(articles):
            key = [article, f"{end:%Y%m%d}"]
            daily = cache.get("wiki_daily", key) if cache else None
            if daily is None:
                if requested:
                    await asyncio.sleep(WIKIMEDIA_PAUSE_SECONDS)
                requested += 1
                try:
                    daily = await _article_daily(client, article, end, headers)
                except RateLimitedError:
                    logger.info("Wikipedia pageviews rate-limited after %d of %d articles; using what was found",
                                index, len(articles))
                    break
                except Exception as exc:  # noqa: BLE001 - one article failing never stops the others
                    logger.info("Wikipedia pageviews failed for %s: %s", article, type(exc).__name__)
                    continue
                if cache:
                    cache.put("wiki_daily", key, daily)
            growth = pageview_growth(daily)
            if growth is None:
                continue
            avg7, pct = growth
            if avg7 >= MIN_DAILY_VIEWS and pct >= MIN_GROWTH_PCT:
                signals.append(TrendSignal(keyword=_title(article)[:120], source="wikipedia_pageviews",
                                           metric="growth_pct_7d", value=round(pct, 1), captured_at=captured,
                                           url=_wiki_url(article)))
    return sorted(signals, key=lambda s: s.value, reverse=True)[:limit]


# --------------------------------------------------------------------------- evidence depth
STOPWORDS = frozenset(
    "a an and are can do does for from how in is it of on or the this to what when why will with you your "
    "really actually new just".split()
)


def search_terms(topic: str, max_terms: int = 6) -> str:
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", topic.lower()) if w not in STOPWORDS]
    return " ".join(words[:max_terms])


def abstract_snippet(abstract: str, limit: int = 220) -> str:
    """The abstract's first sentence (or its start), so the agent sees what a paper found, not just its title."""
    text = " ".join((abstract or "").split())
    if not text:
        return "(no abstract)"
    first = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    if len(first) <= limit:
        return first
    return first[: limit - 1].rsplit(" ", 1)[0] + "…"


def filter_terms(topic: str, max_terms: int = 6) -> str:
    """Search words safe inside an OpenAlex filter value: no commas, colons or leading minus signs."""
    return " ".join(w.strip("-") for w in search_terms(topic, max_terms).replace("-", " ").split() if w.strip("-"))


@dataclass
class EvidenceProbe:
    """Cited works matching the topic in title or abstract, and the best-matching few (title, year, citations)."""

    count: int
    examples: list[str] = field(default_factory=list)


async def evidence_probe(
    topic: str, min_citations: int = 10, cache: SignalCache | None = None, examples: int = 2,
) -> EvidenceProbe | None:
    """How much citable research matches the topic; None if the probe failed (an outage is not "no evidence").

    Matching is in title and abstract only: a full-text match counted 634,835 works for "artificial general
    intelligence" (live, 23 Dec 2026) against 10,332 in title and abstract, so only the latter tells topics apart.
    """
    terms = filter_terms(topic)
    if not terms:
        return EvidenceProbe(0)
    key = [terms, min_citations, examples]
    cached = cache.get("evidence", key) if cache else None
    if cached is not None:
        return EvidenceProbe(**cached)
    params = {
        "per-page": examples, "select": "display_name,publication_year,cited_by_count",
        "filter": f"title_and_abstract.search:{terms},has_abstract:true,is_retracted:false,"
                  f"cited_by_count:>{min_citations - 1}",
    }
    try:
        await pace("openalex", OPENALEX_INTERVAL_SECONDS)
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            response = await get_with_retry(client, OPENALEX_API, params=params, headers=openalex_headers())
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:  # noqa: BLE001 - an outage is unknown depth, never zero
        logger.info("Evidence probe failed for %r: %s", topic, type(exc).__name__)
        return None
    probe = EvidenceProbe(
        count=int(payload.get("meta", {}).get("count", 0)),
        examples=[f"{w.get('display_name', '')[:120]} ({w.get('publication_year')}, cited {w.get('cited_by_count', 0)})"
                  for w in payload.get("results", []) if w.get("display_name")],
    )
    if cache:
        cache.put("evidence", key, {"count": probe.count, "examples": probe.examples})
    return probe


async def evidence_depth(topic: str, min_citations: int = 10, cache: SignalCache | None = None) -> int | None:
    """Count of cited, non-retracted works matching the topic in title or abstract; None if the probe failed."""
    probe = await evidence_probe(topic, min_citations, cache)
    return None if probe is None else probe.count


async def search_recent_works(
    query: str, limit: int = 5, years: int = 3, cache: SignalCache | None = None, today: date | None = None,
) -> list[dict[str, Any]]:
    """Recent, non-retracted OpenAlex works matching the query in title or abstract, with abstracts.

    Normalised like ``reference_sources.query_openalex`` (title, url, abstract, published, venue, cited_by_count).
    Raises on a failed request, so the caller can report the failure instead of "nothing found".
    """
    terms = filter_terms(query, 8)
    if not terms:
        return []
    since = (today or datetime.now(timezone.utc).date()).year - years
    key = [terms, limit, since]
    cached = cache.get("recent_works", key) if cache else None
    if cached is not None:
        return cached
    params = {
        "per-page": limit,
        "filter": f"title_and_abstract.search:{terms},has_abstract:true,is_retracted:false,"
                  f"from_publication_date:{since}-01-01",
    }
    await pace("openalex", OPENALEX_INTERVAL_SECONDS)
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        response = await get_with_retry(client, OPENALEX_API, params=params, headers=openalex_headers())
        response.raise_for_status()
        works = [w for w in (_normalize_work(r) for r in response.json().get("results", [])) if w]
    if cache:
        cache.put("recent_works", key, works)
    return works


async def search_cited_works(query: str, limit: int = 6, min_citations: int = 50) -> list[dict[str, Any]]:
    """The most-cited works with every keyword in their title or abstract: foundational papers and major surveys.

    A relevance search ranks a narrow survey ("LLMs for Arabic") level with the field's main survey; sorting by
    citations brings up "A Survey of Large Language Models" (cited 9,656 times), which no search of 23 Dec 2026 found.
    """
    terms = filter_terms(query, 6)
    if not terms:
        return []
    params = {
        "per-page": limit, "sort": "cited_by_count:desc",
        "filter": f"title_and_abstract.search:{terms},has_abstract:true,is_retracted:false,cited_by_count:>{min_citations - 1}",
    }
    await pace("openalex", OPENALEX_INTERVAL_SECONDS)
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        response = await get_with_retry(client, OPENALEX_API, params=params, headers=openalex_headers())
        response.raise_for_status()
        return [w for w in (_normalize_work(r) for r in response.json().get("results", [])) if w]


TERM_ALIASES = {"llm": ("llm", "large language model"), "llms": ("llm", "large language model")}


def mentions(term: str, text: str) -> bool:
    """Whether ``text`` (lower case) uses ``term``, allowing its common endings (detection ~ detecting)."""
    variants = TERM_ALIASES.get(term, (term if len(term) <= 5 else term[: max(5, len(term) - 3)],))
    return any(v in text for v in variants)


async def search_recent_preprints(
    query: str, limit: int = 5, years: int = 3, cache: SignalCache | None = None, today: date | None = None,
) -> list[dict[str, Any]]:
    """Recent arXiv preprints whose abstract has every keyword, newest first.

    Sorted by relevance within the date range, then by date: sorted by date alone, arXiv's AND let unrelated papers
    through (live, 23 Dec 2026: "Dovetail: ... Out-of-Order Cores" for "LLM hallucination detection"). Every result is
    also checked for all keywords in its title or abstract. Raises on a failed request.
    """
    from app.agent.research_agent import _query_arxiv  # Imported here: research_agent is heavy to load.

    words = search_terms(query, 5).split()
    if not words:
        return []
    end = today or datetime.now(timezone.utc).date()
    key = [words, limit, end.year - years]
    cached = cache.get("recent_preprints", key) if cache else None
    if cached is not None:
        return cached
    arxiv_query = (" AND ".join(f"abs:{w}" for w in words)
                   + f" AND submittedDate:[{end.year - years}01010000 TO {end:%Y%m%d}2359]")
    await pace("arxiv", ARXIV_INTERVAL_SECONDS)
    papers = await _query_arxiv(arxiv_query, None, limit * 3, sort_by="relevance")
    on_topic = [p for p in papers
                if all(mentions(w, f"{p.get('title', '')} {p.get('abstract', '')}".lower()) for w in words)]
    newest = sorted(on_topic, key=lambda p: p.get("published", ""), reverse=True)[:limit]
    if cache:
        cache.put("recent_preprints", key, newest)
    return newest


def depth_bonus(depth: int | None) -> float:
    """Small ranking bonus for deep evidence: about +0.2 per factor of ten works, at most +0.6."""
    return 0.0 if not depth else min(0.6, 0.2 * math.log10(1 + depth))


# --------------------------------------------------------------------------- repeat avoidance
RUN_PREFIX = re.compile(r"^\d{8}-\d{6}-(pipeline-|lesson-|story-)?")


def normalize_topic(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class PastTopics:
    """Topics already produced, read from each run folder under ``output/``."""

    def __init__(self, output_dir: Path) -> None:
        self.entries: list[tuple[str, str]] = []  # (normalized topic, run id)
        if not output_dir.exists():
            return
        for run_dir in sorted(p for p in output_dir.iterdir() if p.is_dir() and RUN_PREFIX.match(p.name)):
            if (run_dir / "scout.json").exists():
                continue  # A scout run proposes topics; it never produced one.
            topic = self._read_topic(run_dir)
            if topic:
                self.entries.append((normalize_topic(topic), run_dir.name))

    @staticmethod
    def _read_topic(run_dir: Path) -> str:
        for name, path in (("orchestrator_result.json", ("script", "topic")), ("lesson.json", ("topic",))):
            file = run_dir / name
            if not file.exists():
                continue
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                for key in path:
                    data = data.get(key) if isinstance(data, dict) else None
                if isinstance(data, str) and data.strip():
                    return data
            except (OSError, ValueError):
                continue
        # Folder names hold the topic, cut short: still enough to catch the same title again.
        return RUN_PREFIX.sub("", run_dir.name).replace("-", " ")

    def covered_by(self, topic: str) -> str | None:
        """The run id that already covered this topic, or None."""
        candidate = normalize_topic(topic)
        if not candidate:
            return None
        for past, run_id in self.entries:
            if not past:
                continue
            if candidate == past or SequenceMatcher(None, candidate, past).ratio() >= 0.85:
                return run_id
            # Run folder names are cut at about 34 characters: a long shared start is the same topic.
            shorter, longer = sorted((candidate, past), key=len)
            if len(shorter) >= 20 and longer.startswith(shorter):
                return run_id
        return None
