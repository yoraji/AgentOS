"""Signals that help TopicDiscovery pick the next reel: real curiosity, evidence depth, and repeat avoidance.

- ``wikipedia_curiosity``: rising Wikipedia reading on AI/technology articles (Wikimedia pageviews API, no key).
  Every signal carries the real numbers and a link; nothing is estimated.
- ``evidence_depth``: how many cited, non-retracted works with abstracts OpenAlex has for a topic. A topic with none
  would fail the fact check later, so discovery drops it before any script work. A failed probe returns None: an
  outage is never read as "no evidence".
- ``PastTopics``: topics already produced (``output/*``), so the same reel is not made twice.
"""

import asyncio
import json
import logging
import math
import re
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote

import httpx

from app.agent.reference_sources import OPENALEX_API, get_with_retry
from app.schemas import TrendSignal

logger = logging.getLogger(__name__)

# Wikimedia asks automated clients for a descriptive User-Agent; no personal details are sent.
WIKIMEDIA_HEADERS = {"User-Agent": "AgentOS-TopicDiscovery/1.0 (educational content research)"}
PAGEVIEWS_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews"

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
# Live (23 Dec 2026): four requests at once drew HTTP 429 from the pageviews API. One at a time, with a pause.
WIKIMEDIA_PAUSE_SECONDS = 0.25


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


async def _article_daily(client: httpx.AsyncClient, article: str, end: date) -> list[int]:
    start = end - timedelta(days=34)
    url = (f"{PAGEVIEWS_API}/per-article/en.wikipedia/all-access/user/{quote(article, safe='')}/daily/"
           f"{start:%Y%m%d}/{end:%Y%m%d}")
    response = await get_with_retry(client, url, headers=WIKIMEDIA_HEADERS)
    if response.status_code == 404:
        return []  # No such article, or no data yet.
    if response.status_code == 429:
        raise RateLimitedError(article)
    response.raise_for_status()
    return [int(item.get("views", 0)) for item in response.json().get("items", [])]


async def _top_ai_titles(client: httpx.AsyncClient, day: date) -> list[str]:
    url = f"{PAGEVIEWS_API}/top/en.wikipedia/all-access/{day:%Y/%m/%d}"
    response = await get_with_retry(client, url, headers=WIKIMEDIA_HEADERS)
    response.raise_for_status()
    articles = (response.json().get("items") or [{}])[0].get("articles", [])
    # Titles with a colon are project or special pages ("Wikipedia:...", "Special:Search"), not topics.
    return [a["article"] for a in articles
            if ":" not in a.get("article", ":") and AI_TECH_TITLE.search(_title(a["article"]))][:10]


async def wikipedia_curiosity(limit: int = 6, today: date | None = None) -> list[TrendSignal]:
    """AI/technology articles people are reading more than usual, as trend signals with real numbers.

    Data for a day appears about a day later, so the window ends yesterday. A source failure returns what was found.
    """
    end = (today or datetime.now(timezone.utc).date()) - timedelta(days=1)
    captured = datetime.now(timezone.utc).isoformat()
    signals: list[TrendSignal] = []
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        articles = list(AI_TECH_WATCHLIST)
        try:
            articles += [a for a in await _top_ai_titles(client, end) if a not in articles]
        except Exception as exc:  # noqa: BLE001 - the watchlist still works without the day's top list
            logger.info("Wikipedia top list unavailable: %s", exc)
        for index, article in enumerate(articles):
            if index:
                await asyncio.sleep(WIKIMEDIA_PAUSE_SECONDS)
            try:
                daily = await _article_daily(client, article, end)
            except RateLimitedError:
                logger.info("Wikipedia pageviews rate-limited after %d of %d articles; using what was found",
                            index, len(articles))
                break
            except Exception as exc:  # noqa: BLE001 - one article failing never stops the others
                logger.info("Wikipedia pageviews failed for %s: %s", article, type(exc).__name__)
                continue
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


async def evidence_depth(topic: str, min_citations: int = 10) -> int | None:
    """Count of cited, non-retracted OpenAlex works with abstracts for the topic; None if the probe failed."""
    terms = search_terms(topic)
    if not terms:
        return 0
    params = {
        "search": terms, "per-page": 1, "select": "id",
        "filter": f"has_abstract:true,is_retracted:false,cited_by_count:>{min_citations - 1}",
    }
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            response = await get_with_retry(client, OPENALEX_API, params=params,
                                            headers={"User-Agent": "AgentOS-TopicDiscovery/1.0"})
            response.raise_for_status()
            return int(response.json().get("meta", {}).get("count", 0))
    except Exception as exc:  # noqa: BLE001 - an outage is unknown depth, never zero
        logger.info("Evidence-depth probe failed for %r: %s", topic, exc)
        return None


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
