"""Discovery sources: one adapter per API, a registry that tracks their health, and a bounded executor.

An adapter turns one API's response into ``DiscoveredItem`` records and raises on failure. Retries live in
``get_with_retry``; timeouts, caching, rate-limit cooldowns and partial results live in ``DiscoveryExecutor``.
"""

import asyncio
import hashlib
import html
import json
import logging
import os
import re
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.agent import reference_sources
from app.agent.discovery.models import DiscoveredItem, Perspective, SearchRecord, SearchSpec, SourceKind
from app.agent.reference_sources import get_with_retry
from app.config import Settings

logger = logging.getLogger(__name__)

USER_AGENT = {"User-Agent": "AgentOs-ResearchAgent/3.2 (educational content research)"}
CROSSREF_API = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
GITHUB_API = "https://api.github.com/search/repositories"
HACKERNEWS_API = "https://hn.algolia.com/api/v1/search"


def _text(raw: Any) -> str:
    """Plain text from a field that may hold HTML or JATS markup."""
    text = re.sub(r"<[^>]+>", " ", html.unescape(str(raw or "")))
    return re.sub(r"^(?:abstract|summary)[\s:.]+(?=[A-Z])", "", re.sub(r"\s+", " ", text).strip(), flags=re.I)


def normalize_doi(raw: str | None) -> str | None:
    match = re.search(r"10\.\d{4,9}/\S+", raw or "")
    return match.group(0).rstrip(".,;)").lower() if match else None


def normalize_arxiv_id(raw: str | None) -> str | None:
    """Bare arXiv ID without its version, so v1 and v3 count as the same paper."""
    match = re.search(r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", (raw or "").strip())
    return match.group(1) if match else None


async def _get_json(
    url: str, params: dict[str, Any], headers: dict[str, str] | None = None, attempts: int = 2
) -> Any:
    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        # One retry only: when a source stays busy, another source is a better use of the time.
        response = await get_with_retry(client, url, attempts, params=params, headers={**USER_AGENT, **(headers or {})})
        response.raise_for_status()
        return response.json()


async def retracted_dois(dois: list[str]) -> set[str]:
    """Which of these DOIs are retracted or withdrawn, according to Crossref (which includes Retraction Watch)."""
    if not dois:
        return set()
    data = await _get_json(CROSSREF_API, {
        "filter": ",".join(f"doi:{d}" for d in dois), "rows": len(dois), "select": "DOI,updated-by",
    })
    return {
        work["DOI"].lower() for work in data["message"]["items"]
        if any(re.search(r"retract|withdraw|removal", u.get("type") or "", re.I) for u in work.get("updated-by") or [])
    }


# --------------------------------------------------------------------------- adapters
async def search_arxiv_source(query: str, limit: int) -> list[DiscoveredItem]:
    from app.agent import research_agent  # Imported late: research_agent imports this package.

    words = list(dict.fromkeys(re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", query.lower())))
    words = [w for w in words if w not in research_agent.STOPWORDS][:5]
    if not words:
        return []
    papers = await research_agent._query_arxiv(arxiv_terms_query(words), None, limit * 2, sort_by="relevance")
    return [arxiv_item(p) for p in on_topic_papers(papers, words)][:limit]


def arxiv_terms_query(words: list[str]) -> str:
    """Every word in the title or abstract. ``all:`` also matches comments and metadata, which let off-topic papers in
    (a power-grid paper for a physics question about force and power, 21 Dec 2026)."""
    return " AND ".join(f"(ti:{w} OR abs:{w})" for w in words)


def on_topic_papers(papers: list[dict[str, Any]], words: list[str]) -> list[dict[str, Any]]:
    """Only papers whose title and abstract really use every keyword (arXiv's own matching is loose)."""
    from app.agent.topic_signals import mentions

    return [p for p in papers
            if all(mentions(w, f"{p.get('title', '')} {p.get('abstract', '')}".lower()) for w in words)]


def arxiv_item(paper: dict[str, Any]) -> DiscoveredItem:
    arxiv_id = normalize_arxiv_id(paper["arxiv_id"]) or paper["arxiv_id"]
    return DiscoveredItem(
        reference_id=f"arxiv:{arxiv_id}", provider="arxiv", kind=SourceKind.PREPRINT, url=paper["url"],
        title=paper["title"], abstract=paper["abstract"], published=paper["published"], authors=paper["authors"],
        venue="arXiv", doi=normalize_doi(paper.get("doi")), arxiv_id=arxiv_id,
        categories=paper.get("categories", []), source_ids={"arxiv": paper["arxiv_id"]},
    )


async def search_cited_openalex_source(query: str, limit: int) -> list[DiscoveredItem]:
    from app.agent.topic_signals import search_cited_works

    return [openalex_item(w) for w in await search_cited_works(query, limit)]


async def search_openalex_source(query: str, limit: int) -> list[DiscoveredItem]:
    return [openalex_item(w) for w in await reference_sources.query_openalex(query, None, limit)]


def openalex_item(work: dict[str, Any]) -> DiscoveredItem:
    doi = normalize_doi(work.get("doi") or work["url"])
    arxiv_id = normalize_arxiv_id(work["url"]) if "arxiv" in work["url"].lower() else None
    if work.get("work_type") == "preprint" or work.get("source_type") == "repository":
        kind = SourceKind.PREPRINT
    elif work.get("source_type") in ("journal", "conference"):
        kind = SourceKind.PEER_REVIEWED
    else:
        kind = SourceKind.SCHOLARLY_OTHER
    return DiscoveredItem(
        reference_id=work["reference_id"], provider="openalex", kind=kind, url=work["url"], title=work["title"],
        abstract=work["abstract"], published=work["published"], authors=work["authors"],
        # query_openalex fills a missing venue with a placeholder; that is not a real venue name.
        venue=None if work.get("venue") == "OpenAlex indexed publication" else work.get("venue"),
        doi=doi, arxiv_id=arxiv_id, cited_by_count=work.get("cited_by_count"),
        categories=work.get("categories", []), source_ids={"openalex": work["reference_id"]},
    )


async def search_crossref_source(query: str, limit: int) -> list[DiscoveredItem]:
    data = await _get_json(CROSSREF_API, {"query.bibliographic": query, "rows": limit, "filter": "has-abstract:true"})
    kinds = {
        "journal-article": SourceKind.PEER_REVIEWED,
        "proceedings-article": SourceKind.PEER_REVIEWED,
        "posted-content": SourceKind.PREPRINT,
    }
    items = []
    for work in data["message"]["items"]:
        doi = normalize_doi(work.get("DOI"))
        title = _text((work.get("title") or [""])[0])
        if not doi or not title:
            continue
        # Crossref date parts may stop at the year or month; keep exactly the precision given.
        parts = ((work.get("issued") or {}).get("date-parts") or [[]])[0]
        items.append(DiscoveredItem(
            reference_id=f"doi:{doi}", provider="crossref",
            kind=kinds.get(work.get("type", ""), SourceKind.SCHOLARLY_OTHER),
            url=f"https://doi.org/{doi}", title=title, abstract=_text(work.get("abstract")),
            published="-".join(f"{p:02d}" for p in parts if p),
            authors=[n for a in (work.get("author") or [])[:8] if (n := f"{a.get('given', '')} {a.get('family', '')}".strip())],
            venue=_text((work.get("container-title") or [""])[0]) or None, doi=doi,
            cited_by_count=work.get("is-referenced-by-count"), source_ids={"crossref": work["DOI"]},
        ))
    return items


async def search_semantic_scholar_source(query: str, limit: int, api_key: str | None = None) -> list[DiscoveredItem]:
    fields = "title,abstract,venue,externalIds,citationCount,publicationTypes,publicationDate,year,url,authors"
    data = await _get_json(
        SEMANTIC_SCHOLAR_API, {"query": query, "limit": limit, "fields": fields}, {"x-api-key": api_key} if api_key else None,
        # Without a key the shared limit is usually used up, and waiting a second does not change that.
        attempts=2 if api_key else 1,
    )
    items = []
    for paper in data.get("data") or []:
        if not paper.get("title"):
            continue
        ids = paper.get("externalIds") or {}
        doi, arxiv_id = normalize_doi(ids.get("DOI")), normalize_arxiv_id(ids.get("ArXiv"))
        venue = paper.get("venue") or None
        if "arxiv" in (venue or "").lower() or "rxiv" in (venue or "").lower() or (arxiv_id and not venue):
            kind = SourceKind.PREPRINT
        elif venue and {"JournalArticle", "Conference"} & set(paper.get("publicationTypes") or []):
            kind = SourceKind.PEER_REVIEWED
        else:
            kind = SourceKind.SCHOLARLY_OTHER
        items.append(DiscoveredItem(
            reference_id=f"s2:{paper['paperId']}", provider="semantic_scholar", kind=kind,
            url=f"https://doi.org/{doi}" if doi else paper.get("url") or f"https://www.semanticscholar.org/paper/{paper['paperId']}",
            title=_text(paper["title"]), abstract=_text(paper.get("abstract")),
            published=paper.get("publicationDate") or str(paper.get("year") or ""),
            authors=[a["name"] for a in (paper.get("authors") or [])[:8] if a.get("name")], venue=venue, doi=doi,
            arxiv_id=arxiv_id, cited_by_count=paper.get("citationCount"),
            source_ids={"semantic_scholar": paper["paperId"]},
        ))
    return items


async def search_github_source(query: str, limit: int) -> list[DiscoveredItem]:
    data = await _get_json(GITHUB_API, {"q": query, "per_page": limit}, {"Accept": "application/vnd.github+json"})
    return [
        DiscoveredItem(
            reference_id=f"gh:{repo['full_name']}", provider="github", kind=SourceKind.IMPLEMENTATION,
            url=repo["html_url"], title=repo["full_name"], abstract=_text(repo.get("description")),
            published=(repo.get("created_at") or "")[:10], categories=(repo.get("topics") or [])[:5],
            source_ids={"github": str(repo["id"])},
            engagement={"stars": repo.get("stargazers_count") or 0, "forks": repo.get("forks_count") or 0},
        )
        for repo in data.get("items") or []
        if not repo.get("fork")
    ]


async def search_hackernews_source(query: str, limit: int) -> list[DiscoveredItem]:
    data = await _get_json(HACKERNEWS_API, {"query": query, "tags": "story", "hitsPerPage": limit})
    return [
        DiscoveredItem(
            reference_id=f"hn:{hit['objectID']}", provider="hackernews", kind=SourceKind.DISCUSSION,
            url=f"https://news.ycombinator.com/item?id={hit['objectID']}", title=_text(hit["title"]),
            abstract=_text(hit.get("story_text"))[:1500], published=(hit.get("created_at") or "")[:10],
            source_ids={"hackernews": hit["objectID"]},
            engagement={"points": hit.get("points") or 0, "comments": hit.get("num_comments") or 0},
        )
        for hit in data.get("hits") or []
        if hit.get("title")
    ]


_DISAMBIGUATION = re.compile(r"\bmay (?:also )?refer to\b|\bmay mean\b", re.I)
_WIKI_SITES = {"wikipedia": "Wikipedia", "wikibooks": "Wikibooks", "wikiversity": "Wikiversity"}


def _wiki_site(api_url: str) -> tuple[str, str]:
    """(host, readable site name) for a MediaWiki api.php URL."""
    host = httpx.URL(api_url).host
    family = next((name for key, name in _WIKI_SITES.items() if key in host), host)
    return host, family


async def search_mediawiki_source(
    api_url: str, provider: str, query: str, limit: int, intro_only: bool = True
) -> list[DiscoveredItem]:
    """Full-text search on any MediaWiki site (Wikipedia, Wikibooks, ...) through its action API, in one request.

    Each page becomes a reference work: its plain-text lead section (or opening text, for textbook pages that have no
    lead) is the "abstract". All pages of one wiki share one author, "<site> contributors", so two pages of one wiki can
    never count as independent confirmation. Wikis state no publication date: ``published`` stays empty and the last
    revision date goes to ``updated``.
    """
    host, site = _wiki_site(api_url)
    params: dict[str, Any] = {
        "action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": limit, "gsrnamespace": 0,
        "prop": "extracts|info|revisions", "rvprop": "timestamp", "explaintext": 1, "exlimit": "max",
        "inprop": "url", "redirects": 1, "format": "json", "formatversion": 2,
    }
    if intro_only:
        params["exintro"] = 1
    else:
        params["exchars"] = 1500
    data = await _get_json(api_url, params)
    pages = sorted((data.get("query") or {}).get("pages") or [], key=lambda p: p.get("index", 999))
    items = []
    for page in pages:
        extract = _text(page.get("extract"))[:3000]
        if len(extract) < 80 or _DISAMBIGUATION.search(extract[:300]):
            continue  # Disambiguation and stub pages define nothing.
        revisions = page.get("revisions") or [{}]
        items.append(DiscoveredItem(
            reference_id=f"wiki:{host}:{page['pageid']}", provider=provider, kind=SourceKind.REFERENCE_WORK,
            url=page.get("fullurl") or f"https://{host}/?curid={page['pageid']}", title=page["title"], abstract=extract,
            authors=[f"{site} contributors"], venue=site,
            updated=(revisions[0].get("timestamp") or page.get("touched") or "")[:10],
            source_ids={provider: str(page["pageid"])},
        ))
    return items


HUGGINGFACE_PAPERS_API = "https://huggingface.co/api/papers/search"
HUGGINGFACE_MODELS_API = "https://huggingface.co/api/models"


def _hf_headers(token: str | None) -> dict[str, str] | None:
    return {"Authorization": f"Bearer {token}"} if token else None


async def search_huggingface_papers_source(query: str, limit: int, token: str | None = None) -> list[DiscoveredItem]:
    """AI papers indexed by Hugging Face Papers. They are arXiv preprints, so they merge with arXiv results by ID."""
    data = await _get_json(HUGGINGFACE_PAPERS_API, {"q": query, "limit": limit}, _hf_headers(token))
    items = []
    for entry in (data if isinstance(data, list) else [])[:limit]:
        paper = entry.get("paper") or entry
        arxiv_id = normalize_arxiv_id(str(paper.get("id") or ""))
        if not arxiv_id or not paper.get("title"):
            continue
        items.append(DiscoveredItem(
            reference_id=f"arxiv:{arxiv_id}", provider="huggingface", kind=SourceKind.PREPRINT,
            url=f"https://arxiv.org/abs/{arxiv_id}", title=_text(paper["title"]), abstract=_text(paper.get("summary")),
            published=(paper.get("publishedAt") or "")[:10],
            authors=[a["name"] for a in (paper.get("authors") or []) if a.get("name") and not a.get("hidden")][:8],
            venue="arXiv", arxiv_id=arxiv_id, source_ids={"huggingface": str(paper["id"])},
            engagement={"upvotes": int(paper.get("upvotes") or 0)},
        ))
    return items


async def search_huggingface_models_source(query: str, limit: int, token: str | None = None) -> list[DiscoveredItem]:
    """Models on the Hugging Face Hub: what exists and is used in practice. Context only, never evidence."""
    data = await _get_json(
        HUGGINGFACE_MODELS_API, {"search": query, "limit": limit, "sort": "downloads", "direction": -1}, _hf_headers(token),
    )
    items = []
    for model in (data if isinstance(data, list) else [])[:limit]:
        model_id = model.get("id") or model.get("modelId")
        if not model_id:
            continue
        task, library = model.get("pipeline_tag"), model.get("library_name")
        tags = [t for t in model.get("tags") or [] if ":" not in t][:6]
        summary = ", ".join(x for x in (f"task: {task}" if task else "", f"library: {library}" if library else "",
                                         f"tags: {' '.join(tags)}" if tags else "") if x)
        items.append(DiscoveredItem(
            reference_id=f"hf:{model_id}", provider="huggingface_models", kind=SourceKind.IMPLEMENTATION,
            url=f"https://huggingface.co/{model_id}", title=model_id, abstract=summary,
            published=(model.get("createdAt") or "")[:10], categories=tags[:5],
            source_ids={"huggingface_models": model_id},
            engagement={"downloads": int(model.get("downloads") or 0), "likes": int(model.get("likes") or 0)},
        ))
    return items


# --------------------------------------------------------------------------- pacing
class SourcePacer:
    """Process-wide politeness gap per API. Every registry and every worker thread shares it, so ten
    accounts researching at once still send one API no more than one request per ``min_interval``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_slot: dict[str, float] = {}

    def reserve(self, name: str, min_interval: float) -> float:
        """Book the next free slot for ``name``; returns how many seconds to wait before using it."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot.get(name, float("-inf")))
            self._next_slot[name] = slot + min_interval
            return slot - now


SOURCE_PACER = SourcePacer()


# --------------------------------------------------------------------------- registry
SearchFn = Callable[[str, int], Awaitable[list[DiscoveredItem]]]


@dataclass
class DiscoverySource:
    name: str
    description: str
    search: SearchFn
    perspectives: tuple[Perspective, ...]
    min_interval_seconds: float = 1.0  # Politeness gap between two requests to this API.
    last_resort: bool = False  # Suggested only when the other sources for a question are used up.
    failures: int = 0
    unavailable_until: float = 0.0
    last_error: str | None = None
    last_request_at: float = field(default=float("-inf"))

    @property
    def available(self) -> bool:
        return time.monotonic() >= self.unavailable_until


class SourceRegistry:
    """Which sources exist, what each is good for, and whether it is answering right now."""

    FAILURES_BEFORE_COOLDOWN = 2
    COOLDOWN_SECONDS = 120.0

    def __init__(self) -> None:
        self._sources: dict[str, DiscoverySource] = {}

    def register(self, source: DiscoverySource) -> None:
        if source.name in self._sources:
            raise ValueError(f"Source '{source.name}' is already registered")
        self._sources[source.name] = source

    def get(self, name: str) -> DiscoverySource | None:
        return self._sources.get(name)

    def names(self) -> list[str]:
        return list(self._sources)

    def is_available(self, name: str) -> bool:
        source = self._sources.get(name)
        return source is not None and source.available

    def describe(self) -> str:
        return "; ".join(f"{s.name} ({s.description})" for s in self._sources.values())

    def subset(self, names: list[str] | tuple[str, ...]) -> "SourceRegistry":
        """A registry holding only the named sources (an account's allow-list). Unknown names are an error,
        so a typo in a profile cannot silently leave an account with fewer sources than it asked for."""
        unknown = [n for n in names if n not in self._sources]
        if unknown:
            raise ValueError(f"Unknown discovery source(s): {', '.join(unknown)}. Known: {', '.join(self._sources)}")
        out = SourceRegistry()
        for name in names:
            out.register(self._sources[name])
        return out

    def record_success(self, name: str) -> None:
        source = self._sources[name]
        source.failures, source.last_error = 0, None

    def record_failure(self, name: str, error: str, retry_after: float | None = None) -> None:
        source = self._sources[name]
        source.failures += 1
        source.last_error = error
        if retry_after is not None or source.failures >= self.FAILURES_BEFORE_COOLDOWN:
            source.unavailable_until = time.monotonic() + (retry_after or self.COOLDOWN_SECONDS)


def default_registry(settings: Settings) -> SourceRegistry:
    async def semantic_scholar(query: str, limit: int) -> list[DiscoveredItem]:
        return await search_semantic_scholar_source(query, limit, settings.semantic_scholar_api_key)

    async def wikipedia(query: str, limit: int) -> list[DiscoveredItem]:
        return await search_mediawiki_source(settings.wikipedia_api_url, "wikipedia", query, limit, intro_only=True)

    async def mediawiki(query: str, limit: int) -> list[DiscoveredItem]:
        # Textbook chapters often have no lead section, so their opening text is read instead.
        return await search_mediawiki_source(settings.mediawiki_api_url, "mediawiki", query, limit, intro_only=False)

    async def huggingface(query: str, limit: int) -> list[DiscoveredItem]:
        return await search_huggingface_papers_source(query, limit, settings.huggingface_token)

    async def huggingface_models(query: str, limit: int) -> list[DiscoveredItem]:
        return await search_huggingface_models_source(query, limit, settings.huggingface_token)

    textbooks = _wiki_site(settings.mediawiki_api_url)[1]
    has_key = bool(settings.semantic_scholar_api_key)
    registry = SourceRegistry()
    for source in (
        DiscoverySource("openalex", "all scholarly fields, citations", search_openalex_source, ("evidence", "critical", "human", "practical")),
        DiscoverySource(
            "openalex_cited",
            "the most-cited works containing every keyword: foundational papers and major surveys; best for what a "
            "field is, how it works and its well-known limits (2-4 keywords, e.g. 'large language model survey')",
            search_cited_openalex_source, ("evidence", "critical"),
        ),
        DiscoverySource("crossref", "DOI-registered publications, all fields", search_crossref_source, ("evidence", "critical", "practical")),
        DiscoverySource(
            "semantic_scholar",
            "papers in all fields, citations" if has_key else "papers in all fields; usually refuses requests, use only as a last resort",
            semantic_scholar, ("evidence", "critical", "human"), last_resort=not has_key,
        ),
        DiscoverySource("arxiv", "preprints: AI, CS, physics, maths", search_arxiv_source, ("evidence", "critical"), 3.0),
        DiscoverySource("github", "software implementations; context only", search_github_source, ("practical",)),
        DiscoverySource("hackernews", "developer opinion; context only", search_hackernews_source, ("human", "practical")),
        DiscoverySource(
            "wikipedia", "encyclopedia articles: definitions and overviews of established concepts (secondary source)",
            wikipedia, ("evidence", "practical"),
        ),
        DiscoverySource(
            "mediawiki", f"{textbooks} pages via the MediaWiki API: open textbooks and tutorials (secondary source)",
            mediawiki, ("evidence", "practical"),
        ),
        DiscoverySource("huggingface", "AI/ML papers on Hugging Face Papers (arXiv preprints)", huggingface, ("evidence", "critical")),
        DiscoverySource("huggingface_models", "models on the Hugging Face Hub; context only", huggingface_models, ("practical",)),
    ):
        registry.register(source)
    return registry


# --------------------------------------------------------------------------- cache
class SearchCache:
    """Successful searches on disk, so repeated runs are fast, polite and reproducible."""

    def __init__(self, directory: Path, ttl_hours: float) -> None:
        self.directory = directory
        self.ttl_seconds = ttl_hours * 3600

    def _path(self, source: str, query: str, limit: int) -> Path:
        key = json.dumps([1, source, " ".join(query.lower().split()), limit])
        return self.directory / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"

    def get(self, source: str, query: str, limit: int) -> list[DiscoveredItem] | None:
        path = self._path(source, query, limit)
        try:
            if self.ttl_seconds <= 0 or time.time() - path.stat().st_mtime > self.ttl_seconds:
                return None
            return [DiscoveredItem.model_validate(i) for i in json.loads(path.read_text(encoding="utf-8"))["items"]]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring unreadable discovery cache entry %s: %s", path.name, exc)
            return None

    def put(self, source: str, query: str, limit: int, items: list[DiscoveredItem]) -> None:
        if self.ttl_seconds <= 0 or not items:
            return
        path = self._path(source, query, limit)
        payload = {"source": source, "query": query, "items": [i.model_dump(mode="json") for i in items]}
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:  # The cache is an optimisation; research goes on without it.
            logger.warning("Could not write discovery cache: %s", exc)


# --------------------------------------------------------------------------- executor
SearchOutcome = tuple[SearchRecord, list[DiscoveredItem]]


class DiscoveryExecutor:
    """Runs different sources at the same time and searches to one source in turn.

    ``total_timeout`` must stay below the ReAct tool timeout: a tool timeout would discard everything,
    while this deadline keeps whatever has already arrived.
    """

    def __init__(
        self,
        registry: SourceRegistry,
        cache: SearchCache | None = None,
        search_timeout: float = 15.0,
        total_timeout: float = 35.0,
    ) -> None:
        self.registry = registry
        self.cache = cache
        self.search_timeout = search_timeout
        self.total_timeout = total_timeout

    async def run(self, specs: list[SearchSpec], round_number: int = 1, limit: int = 6) -> list[SearchOutcome]:
        outcomes: dict[int, SearchOutcome] = {}
        by_source: dict[str, list[int]] = {}
        for index, spec in enumerate(specs):
            by_source.setdefault(spec.source, []).append(index)

        async def run_source(indexes: list[int]) -> None:
            for i in indexes:
                outcomes[i] = await self._search(specs[i], round_number, limit)

        tasks = [asyncio.create_task(run_source(indexes)) for indexes in by_source.values()]
        try:
            done, pending = await asyncio.wait(tasks, timeout=self.total_timeout)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            raise
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()  # _search reports source errors as records, so anything raised here is a bug.
        return [
            outcomes.get(i)
            or (self._record(spec, round_number, "timeout", error=f"No answer within {self.total_timeout:g}s overall"), [])
            for i, spec in enumerate(specs)
        ]

    @staticmethod
    def _record(spec: SearchSpec, round_number: int, status: Any, **extra: Any) -> SearchRecord:
        return SearchRecord(round=round_number, status=status, **spec.model_dump(), **extra)

    async def _search(self, spec: SearchSpec, round_number: int, limit: int) -> SearchOutcome:
        source = self.registry.get(spec.source)
        if source is None:
            error = f"Unknown source. Use one of: {', '.join(self.registry.names())}"
            return self._record(spec, round_number, "error", error=error), []
        if self.cache and (cached := self.cache.get(spec.source, spec.query, limit)) is not None:
            return self._record(spec, round_number, "ok", returned=len(cached), cached=True), cached
        if not source.available:
            return self._record(spec, round_number, "unavailable", error=source.last_error), []

        wait = SOURCE_PACER.reserve(source.name, source.min_interval_seconds)
        if wait > 0:
            await asyncio.sleep(wait)
        start = source.last_request_at = time.monotonic()
        items: list[DiscoveredItem] = []
        status, error, retry_after = "ok", None, None
        try:
            items = await asyncio.wait_for(source.search(spec.query, limit), self.search_timeout)
            status = "ok" if items else "empty"
        except TimeoutError:
            status, error = "timeout", f"No answer within {self.search_timeout:g}s"
        except httpx.HTTPStatusError as exc:
            error = f"HTTP {exc.response.status_code}"
            # GitHub reports an exhausted quota as 403.
            if exc.response.status_code == 429 or exc.response.headers.get("x-ratelimit-remaining") == "0":
                status, retry_after = "rate_limited", _retry_after(exc.response)
            else:
                status = "error"
        except Exception as exc:  # noqa: BLE001 - one broken source must not lose the others' results
            status, error = "error", f"{type(exc).__name__}: {exc}"[:200]
        latency = round((time.monotonic() - start) * 1000, 1)

        if error:
            self.registry.record_failure(spec.source, error, retry_after)
        else:
            self.registry.record_success(spec.source)
            if self.cache:
                self.cache.put(spec.source, spec.query, limit, items)
        logger.info(
            "discovery search source=%s status=%s returned=%d latency_ms=%.0f query=%r error=%s",
            spec.source, status, len(items), latency, spec.query, error,
        )
        return self._record(spec, round_number, status, returned=len(items), latency_ms=latency, error=error), items


def _retry_after(response: httpx.Response) -> float:
    try:
        return max(1.0, float(response.headers.get("retry-after", "")))
    except ValueError:
        return 60.0
