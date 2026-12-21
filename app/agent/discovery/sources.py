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
    papers = await research_agent._query_arxiv(" AND ".join(f"all:{w}" for w in words), None, limit, sort_by="relevance")
    return [arxiv_item(p) for p in papers]


def arxiv_item(paper: dict[str, Any]) -> DiscoveredItem:
    arxiv_id = normalize_arxiv_id(paper["arxiv_id"]) or paper["arxiv_id"]
    return DiscoveredItem(
        reference_id=f"arxiv:{arxiv_id}", provider="arxiv", kind=SourceKind.PREPRINT, url=paper["url"],
        title=paper["title"], abstract=paper["abstract"], published=paper["published"], authors=paper["authors"],
        venue="arXiv", doi=normalize_doi(paper.get("doi")), arxiv_id=arxiv_id,
        categories=paper.get("categories", []), source_ids={"arxiv": paper["arxiv_id"]},
    )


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

    has_key = bool(settings.semantic_scholar_api_key)
    registry = SourceRegistry()
    for source in (
        DiscoverySource("openalex", "all scholarly fields, citations", search_openalex_source, ("evidence", "critical", "human", "practical")),
        DiscoverySource("crossref", "DOI-registered publications, all fields", search_crossref_source, ("evidence", "critical", "practical")),
        DiscoverySource(
            "semantic_scholar",
            "papers in all fields, citations" if has_key else "papers in all fields; usually refuses requests, use only as a last resort",
            semantic_scholar, ("evidence", "critical", "human"), last_resort=not has_key,
        ),
        DiscoverySource("arxiv", "preprints: AI, CS, physics, maths", search_arxiv_source, ("evidence", "critical"), 3.0),
        DiscoverySource("github", "software implementations; context only", search_github_source, ("practical",)),
        DiscoverySource("hackernews", "developer opinion; context only", search_hackernews_source, ("human", "practical")),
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

        wait = source.last_request_at + source.min_interval_seconds - time.monotonic()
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
