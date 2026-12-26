import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.agent.discovery.session import DiscoverArgs, DiscoveryToolkit, ExtractEvidenceArgs
from app.agent.discovery.sources import arxiv_terms_query, default_registry, on_topic_papers
from app.agent.discovery.audit import audit_research
from app.agent.discovery.models import DiscoveryReport
from app.agent.discovery.outcome import ResearchController, question_outcomes
from app.agent.discovery.synthesis import synthesize
from app.agent.evidence_graph import EvidenceGraph, evidence_confidence
from app.agent.llm import LLMFailureError, ProviderError, record_provider_calls
from app.agent.react import ReActEngine, ReActState, ToolRegistry
from app.agent.react.engine import CancelCheck, ReActEventCallback
from app.agent.react.state import ReActDecision
from app.agent.reference_sources import (
    build_reference_brief,
    extract_reference_claims,
    filter_references,
    finding_strength,
    get_with_retry,
    is_on_topic,
    is_arxiv_task,
    match_evergreen,
    query_openalex,
)
from app.config import Settings, get_settings
from app.schemas import ResearchBrief, ResearchSource, ResearchResponse, VerifiedClaim

logger = logging.getLogger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

STOPWORDS = {
    "find", "latest", "recent", "interesting", "ai", "research", "developments", "development",
    "papers", "paper", "about", "the", "a", "an", "and", "or", "of", "in", "on", "for", "to",
    "three", "two", "one", "some", "new", "news", "trends", "trend", "discovery", "discovery",
}


class ArxivSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=160)
    max_results: int = Field(default=4, ge=1, le=6)


class FetchPaperArgs(BaseModel):
    arxiv_id: str = Field(pattern=r"^\d{4}\.\d{4,5}(v\d+)?$")


class ExtractClaimsArgs(BaseModel):
    arxiv_id: str = Field(pattern=r"^\d{4}\.\d{4,5}(v\d+)?$")


class AssessRelevanceArgs(BaseModel):
    arxiv_id: str | None = Field(default=None, pattern=r"^\d{4}\.\d{4,5}(v\d+)?$")
    reference_id: str | None = Field(default=None, min_length=3, max_length=80)
    focus: str = Field(default="practical impact for students and young professionals", max_length=160)


class SearchReferencesArgs(BaseModel):
    query: str = Field(min_length=2, max_length=160)
    max_results: int = Field(default=4, ge=1, le=6)


class FetchReferenceArgs(BaseModel):
    reference_id: str = Field(min_length=3, max_length=80)


class ExtractReferenceClaimsArgs(BaseModel):
    reference_id: str = Field(min_length=3, max_length=80)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", _clean(text))
    return [p.strip() for p in parts if len(p.strip()) > 25]


async def _query_arxiv(
    search_query: str | None, id_list: str | None, max_results: int, sort_by: str = "submittedDate"
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"max_results": max_results}
    if id_list:
        params["id_list"] = id_list
    else:
        params["search_query"] = search_query
        params["sortBy"] = sort_by
        params["sortOrder"] = "descending"

    headers = {"User-Agent": "AgentOs-ResearchAgent/1.0 (educational content research)"}
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        response = await get_with_retry(client, ARXIV_API, params=params, headers=headers)
        response.raise_for_status()

    root = ET.fromstring(response.text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ATOM_NS):
        raw_id = entry.findtext("a:id", default="", namespaces=ATOM_NS)
        arxiv_id = raw_id.rstrip("/").split("/")[-1]
        pdf_url = ""
        for link in entry.findall("a:link", ATOM_NS):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "url": raw_id.replace("http://", "https://"),
                "pdf_url": pdf_url,
                "title": _clean(entry.findtext("a:title", default="", namespaces=ATOM_NS)),
                "abstract": _clean(entry.findtext("a:summary", default="", namespaces=ATOM_NS)),
                "published": entry.findtext("a:published", default="", namespaces=ATOM_NS)[:10],
                "authors": [
                    _clean(a.findtext("a:name", default="", namespaces=ATOM_NS))
                    for a in entry.findall("a:author", ATOM_NS)
                ][:4],
                "categories": [c.attrib.get("term", "") for c in entry.findall("a:category", ATOM_NS)][:4],
                "doi": entry.findtext("arxiv:doi", default=None, namespaces=ATOM_NS),
            }
        )
    return papers


async def search_arxiv(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    raw_query = args["query"]
    keywords = [
        w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", raw_query.lower())
        if w not in STOPWORDS
    ][:3]
    # No forced category: "cat:cs.AI" gave a physics question only AI papers (21 Dec 2026). An explicit query is kept.
    if any(tok in raw_query for tok in ("cat:", "ti:", "abs:", "all:")):
        search_query = raw_query.replace("+", " ")
    elif keywords:
        search_query = arxiv_terms_query(keywords)
    else:
        return {"summary": "No search terms left after removing common words; give 2-4 technical keywords."}

    # Newest-first only suits requests for news; otherwise it buries the papers that matter.
    wants_news = any(w in state.task.lower() for w in ("recent", "latest", "new ", "news"))
    order = {} if wants_news else {"sort_by": "relevance"}
    papers = await _query_arxiv(search_query, None, args["max_results"], **order)
    if keywords:
        papers = [p for p in on_topic_papers(papers, keywords) if is_on_topic(state.task, p["title"], p["abstract"])]

    found = {p["arxiv_id"] for p in papers}
    state.artifacts["papers"] = papers + [p for p in state.artifacts.get("papers") or [] if p["arxiv_id"] not in found]
    state.artifacts["search_query"] = search_query
    lines = [f"Found {len(papers)} recent arXiv papers (query: {search_query}):"]
    for p in papers:
        lines.append(f"- [{p['arxiv_id']}] {p['title']} ({p['published']})")
    return {"summary": "\n".join(lines), "count": len(papers), "papers": papers}


async def fetch_paper(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    arxiv_id = args["arxiv_id"]
    papers = await _query_arxiv(None, arxiv_id, 1)
    if not papers:
        raise ValueError(f"No arXiv record found for {arxiv_id}")
    paper = papers[0]
    state.artifacts.setdefault("fetched", {})[arxiv_id] = paper
    return {
        "summary": (
            f"Verified {paper['url']}\nTitle: {paper['title']}\n"
            f"Authors: {', '.join(paper['authors'])}\nPublished: {paper['published']}\n"
            f"Categories: {', '.join(paper['categories'])}\nAbstract: {paper['abstract'][:900]}"
        ),
        "paper": paper,
    }


def _extract_from_abstract(paper: dict[str, Any]) -> dict[str, Any]:
    sentences = [s for s in _split_sentences(paper["abstract"]) if len(s) <= 380]
    contribution_markers = (
        "we introduce", "we propose", "we present", "we show", "we demonstrate", "we develop",
        "we instantiate", "we evaluate", "we find", "our benchmark", "our method", "our model",
        "our results", "achieves", "outperforms", "enables", "division of labor", "case study",
    )
    limitation_markers = (
        "however", "limitation", "degradation", "fails", "failure", "challenge", "exposing",
        "bottleneck", "lack", "shallow", "struggle", "preventing", "need for",
    )

    claims: list[dict[str, str]] = []
    limitations: list[str] = []
    # Results first, then what was built; abstract order otherwise.
    for sentence in sorted(sentences, key=finding_strength, reverse=True):
        low = sentence.lower()
        is_contribution = any(m in low for m in contribution_markers)
        if is_contribution and len(claims) < 3:
            claims.append(
                {
                    "claim": sentence,
                    "source_url": paper["url"],
                    "evidence": sentence,
                    "kind": "capability",
                }
            )
        elif any(m in low for m in limitation_markers) and len(limitations) < 3:
            limitations.append(sentence)

    if not claims and sentences:
        claims.append(
            {
                "claim": sentences[0],
                "source_url": paper["url"],
                "evidence": sentences[0],
                "kind": "finding",
            }
        )
    if not claims:
        raise ValueError(f"Could not extract a verifiable claim from {paper['arxiv_id']}")
    return {"claims": claims, "limitations": limitations}


async def extract_claims(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    arxiv_id = args["arxiv_id"]
    paper = state.artifacts.get("fetched", {}).get(arxiv_id)
    if not paper:
        cached = next((p for p in state.artifacts.get("papers", []) if p["arxiv_id"] == arxiv_id), None)
        if cached is None:
            raise ValueError(f"Paper {arxiv_id} must be fetched before extracting claims")
        paper = cached

    extracted = _extract_from_abstract(paper)
    claims = extracted["claims"]
    limitations = extracted["limitations"]
    state.artifacts.setdefault("claims", {})[arxiv_id] = extracted
    return {
        "summary": "Supported claims:\n- " + "\n- ".join(c["claim"] for c in claims)
        + ("\nLimitations:\n- " + "\n- ".join(limitations) if limitations else ""),
        "claims": claims,
        "limitations": limitations,
    }


async def search_references(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    evergreen = match_evergreen(state.task)
    query = args["query"]
    if evergreen:
        query = evergreen.get("query") or evergreen.get("arxiv_query") or query
    refs: list[dict[str, Any]] = []
    # Ask for extra results: off-topic and uncited ones are dropped below.
    related_task = query_openalex(query, None, args["max_results"] * 3)
    if evergreen and evergreen.get("doi"):
        # Pinned DOI lookup and related search are independent: run them concurrently.
        # A failed pinned lookup must not discard the related-search results.
        pinned_result, related_result = await asyncio.gather(
            query_openalex(None, None, 1, doi=evergreen["doi"]), related_task, return_exceptions=True
        )
        if isinstance(related_result, BaseException):
            raise related_result
        related = related_result
        if not isinstance(pinned_result, BaseException):
            refs = pinned_result
            for pinned in refs:
                pinned["is_canonical"] = True
    else:
        related = await related_task
    seen = {r["reference_id"] for r in refs}
    refs.extend(r for r in related if r["reference_id"] not in seen)
    refs = filter_references(state.task, refs)[: args["max_results"]]
    if not refs and query != args["query"]:
        await asyncio.sleep(0.4)
        refs = filter_references(state.task, await query_openalex(args["query"], None, args["max_results"]))
    if not refs:
        simpler = " ".join(re.findall(r"[a-zA-Z]{4,}", args["query"])[:2])
        if simpler:
            await asyncio.sleep(0.4)
            refs = filter_references(state.task, await query_openalex(simpler, None, args["max_results"]))
    found = {r["reference_id"] for r in refs}
    state.artifacts["references"] = refs + [
        r for r in state.artifacts.get("references") or [] if r["reference_id"] not in found
    ]
    state.artifacts["reference_query"] = query
    if not refs:
        return {"summary": f"No OpenAlex references with abstracts found for '{query}'.", "count": 0, "references": []}
    lines = [f"Found {len(refs)} scholarly references (query: {query}):"]
    for r in refs:
        lines.append(f"- [{r['reference_id']}] {r['title']} ({r['published']}, cited {r['cited_by_count']}x)")
    return {"summary": "\n".join(lines), "count": len(refs), "references": refs}


async def fetch_reference(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    ref_id = args["reference_id"]
    cached = next(
        (r for r in state.artifacts.get("references", []) if r["reference_id"] == ref_id),
        None,
    )
    refs = await query_openalex(None, ref_id, 1)
    if not refs:
        if cached is not None:
            refs = [cached]
        else:
            raise ValueError(f"No OpenAlex record found for {ref_id}")
    ref = refs[0]
    state.artifacts.setdefault("fetched_refs", {})[ref_id] = ref
    return {
        "summary": (
            f"Verified {ref['url']}\nTitle: {ref['title']}\n"
            f"Venue: {ref['venue']}\nPublished: {ref['published']}\n"
            f"Authors: {', '.join(ref['authors'])}\nAbstract: {ref['abstract'][:900]}"
        ),
        "reference": ref,
    }


async def extract_reference_claims_tool(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    ref_id = args["reference_id"]
    ref = state.artifacts.get("fetched_refs", {}).get(ref_id)
    if not ref:
        cached = next(
            (r for r in state.artifacts.get("references", []) if r["reference_id"] == ref_id),
            None,
        )
        if cached is None:
            raise ValueError(f"Reference {ref_id} must be fetched before extracting claims")
        ref = cached
    extracted = extract_reference_claims(ref["abstract"], ref["url"])
    state.artifacts.setdefault("ref_claims", {})[ref_id] = extracted
    return {
        "summary": "Supported findings:\n- " + "\n- ".join(c["claim"] for c in extracted["claims"])
        + ("\nLimitations:\n- " + "\n- ".join(extracted["limitations"]) if extracted["limitations"] else ""),
        "claims": extracted["claims"],
        "limitations": extracted["limitations"],
    }


async def assess_relevance(args: dict[str, Any], state: ReActState) -> dict[str, Any]:
    arxiv_id = args.get("arxiv_id")
    ref_id = args.get("reference_id")
    paper = None
    if arxiv_id:
        paper = state.artifacts.get("fetched", {}).get(arxiv_id)
    elif ref_id:
        paper = state.artifacts.get("fetched_refs", {}).get(ref_id)
    else:
        raise ValueError("Either arxiv_id or reference_id is required")
    if not paper:
        raise ValueError(f"Source {arxiv_id or ref_id} must be fetched before assessing relevance")

    text = f"{paper['title']} {paper['abstract']}".lower()
    high_signal = {
        "agent": 0.16, "multimodal": 0.12, "coding": 0.12, "software": 0.10, "search": 0.10,
        "reasoning": 0.10, "benchmark": 0.08, "productivity": 0.08, "education": 0.10,
        "tool": 0.10, "memory": 0.08, "hallucination": 0.10, "reliability": 0.08,
    }
    score = 0.55 + sum(v for k, v in high_signal.items() if k in text)
    try:
        published = datetime.fromisoformat(paper["published"]).replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - published).days
        if age_days <= 14:
            score += 0.12
        elif age_days <= 45:
            score += 0.06
    except ValueError:
        age_days = 999

    if ref_id:
        high_signal_ref = {
            "habit": 0.12, "motivation": 0.12, "procrastinat": 0.12, "attention": 0.10,
            "memory": 0.10, "brain": 0.10, "sleep": 0.10, "learning": 0.10, "self-control": 0.10,
            "space": 0.10, "quantum": 0.10, "ocean": 0.10, "review": 0.06, "meta-analysis": 0.10,
        }
        score = 0.58 + sum(v for k, v in high_signal_ref.items() if k in text)
        if int(paper.get("cited_by_count", 0)) >= 100:
            score += 0.08
    score = round(min(0.98, max(0.40, score)), 2)
    if ref_id:
        if any(k in text for k in ("habit", "procrastinat", "motivation", "attention", "self-control", "goal")):
            domain = "everyday motivation, habits, and self-discipline"
        elif any(k in text for k in ("brain", "memory", "sleep", "learning", "neuro")):
            domain = "how the brain learns, remembers, and adapts"
        else:
            domain = "fascinating science that reshapes how we see reality"
    elif any(k in text for k in ("coding", "code", "software", "programming", "vllm")):
        domain = "AI coding assistants and software verification"
    elif any(k in text for k in ("multimodal", "image", "vision")):
        domain = "multimodal AI agents that reason over images"
    elif "agent" in text:
        domain = "autonomous AI agents and tool use"
    else:
        domain = "large language model capabilities and limits"

    relevance = {
        "score": score,
        "audience_relevance": (
            f"Relevant to students and young professionals curious about {domain} "
            f"({', '.join(paper['categories'][:2]) or paper.get('venue', 'research')}), published {paper['published']}."
        ),
    }
    state.artifacts.setdefault("relevance", {})[arxiv_id or ref_id] = relevance
    return {"summary": f"Audience relevance {score}/1.00 — {relevance['audience_relevance']}", **relevance}


class ResearchOfflinePolicy:
    def __init__(self, max_iterations: int = 8) -> None:
        self.max_iterations = max_iterations

    def decide(self, state: ReActState) -> ReActDecision:
        if not is_arxiv_task(state.task):
            return self._decide_reference(state)
        papers = state.artifacts.get("papers")
        if papers is None:
            failed_searches = [
                s for s in state.steps if s.action == "search_arxiv" and s.status == "error"
            ]
            if failed_searches:
                return ReActDecision(
                    thought="The broad search hit a network error; I will retry once with a simpler category query.",
                    action="search_arxiv",
                    arguments={"query": "cat:cs.AI AND all:agent", "max_results": 4},
                )
            return ReActDecision(
                thought="I need to discover recent AI papers before I can verify any claims.",
                action="search_arxiv",
                arguments={"query": state.task, "max_results": 4},
            )
        if not papers:
            return ReActDecision(
                thought="The search returned no usable papers, so I must broaden the query.",
                action="search_arxiv",
                arguments={"query": " ".join(re.findall(r"[a-zA-Z]{5,}", state.task)[-2:]) or "AI agent", "max_results": 6},
            )

        fetched = state.artifacts.setdefault("fetched", {})
        claims_map = state.artifacts.setdefault("claims", {})
        relevance_map = state.artifacts.setdefault("relevance", {})

        verified_papers = [p for p in papers if p["arxiv_id"] in claims_map]
        primary = max(
            verified_papers or papers,
            key=lambda p: self._paper_rank(p, fetched, claims_map, prefer_verified=True),
        )
        pid = primary["arxiv_id"]

        if pid not in fetched:
            return ReActDecision(
                thought=f"Paper {pid} ('{primary['title'][:70]}') looks most relevant; I need to verify its full abstract.",
                action="fetch_paper",
                arguments={"arxiv_id": pid},
            )
        if pid not in claims_map:
            return ReActDecision(
                thought="The paper is verified; now I will extract only claims directly supported by its abstract.",
                action="extract_claims",
                arguments={"arxiv_id": pid},
            )
        if pid not in relevance_map:
            return ReActDecision(
                thought="Claims are extracted; next I will score relevance for students and young professionals.",
                action="assess_relevance",
                arguments={"arxiv_id": pid},
            )

        in_progress_second = [p for p in papers if p["arxiv_id"] in fetched and p["arxiv_id"] not in claims_map]
        unverified = [p for p in papers if p["arxiv_id"] not in claims_map]
        if in_progress_second:
            spid = in_progress_second[0]["arxiv_id"]
            return ReActDecision(
                thought="Second paper metadata is fetched; I must extract its claims before finishing.",
                action="extract_claims",
                arguments={"arxiv_id": spid},
            )
        if unverified and state.iterations + 3 <= self.max_iterations:
            second = max(unverified, key=lambda p: self._paper_rank(p, fetched, claims_map, prefer_verified=False))
            spid = second["arxiv_id"]
            if self._paper_rank(second, fetched, claims_map, prefer_verified=False) >= 2.5:
                return ReActDecision(
                    thought=f"I have budget for a second source to cross-check claims; fetching {spid} ('{second['title'][:60]}').",
                    action="fetch_paper",
                    arguments={"arxiv_id": spid},
                )

        brief = build_brief_from_state(state, pid)
        state.artifacts["grounded_brief"] = brief
        return ReActDecision(
            thought=f"I have {len(claims_map)} verified source(s) with abstract-supported claims in the Evidence Graph. Task complete.",
            final=brief.model_dump(),
        )

    def _decide_reference(self, state: ReActState) -> ReActDecision:
        refs = state.artifacts.get("references")
        if refs is None:
            failed = [s for s in state.steps if s.action == "search_references" and s.status == "error"]
            evergreen = match_evergreen(state.task)
            query = (evergreen or {}).get("query") or " ".join(
                w for w in re.findall(r"[a-zA-Z]{4,}", state.task.lower()) if w not in STOPWORDS
            )[:120]
            if failed and evergreen:
                query = evergreen["query"]
            return ReActDecision(
                thought="This topic needs established scholarly evidence rather than an AI preprint; searching peer-reviewed references.",
                action="search_references",
                arguments={"query": query or "human behavior psychology", "max_results": 4},
            )
        if not refs:
            return ReActDecision(
                thought="No references with abstracts were found; broadening to the two core concept terms.",
                action="search_references",
                arguments={"query": " ".join(re.findall(r"[a-zA-Z]{4,}", state.task.lower())[:2]), "max_results": 5},
            )

        fetched = state.artifacts.setdefault("fetched_refs", {})
        claims_map = state.artifacts.setdefault("ref_claims", {})
        relevance_map = state.artifacts.setdefault("relevance", {})

        verified = [r for r in refs if r["reference_id"] in claims_map]
        primary = max(
            verified or refs,
            key=lambda r: self._paper_rank(r, fetched, claims_map, prefer_verified=True),
        )
        rid = primary["reference_id"]

        if rid not in fetched:
            return ReActDecision(
                thought=f"Reference {rid} ('{primary['title'][:65]}') looks strongest; verifying its canonical abstract.",
                action="fetch_reference",
                arguments={"reference_id": rid},
            )
        if rid not in claims_map:
            return ReActDecision(
                thought="The reference is verified; now extracting only findings and limitations stated in its abstract.",
                action="extract_reference_claims",
                arguments={"reference_id": rid},
            )
        if rid not in relevance_map:
            return ReActDecision(
                thought="Findings are extracted; next I will assess relevance for a general TikTok audience.",
                action="assess_relevance",
                arguments={"reference_id": rid},
            )

        in_progress = [r for r in refs if r["reference_id"] in fetched and r["reference_id"] not in claims_map]
        unverified = [r for r in refs if r["reference_id"] not in claims_map]
        if in_progress:
            return ReActDecision(
                thought="Second reference is fetched; extracting its claims to cross-check the first.",
                action="extract_reference_claims",
                arguments={"reference_id": in_progress[0]["reference_id"]},
            )
        if unverified and state.iterations + 3 <= self.max_iterations:
            second = max(unverified, key=lambda r: self._paper_rank(r, fetched, claims_map, prefer_verified=False))
            if self._paper_rank(second, fetched, claims_map, prefer_verified=False) >= 3.0:
                return ReActDecision(
                    thought=f"Budget allows cross-checking a second independent reference ({second['reference_id']}).",
                    action="fetch_reference",
                    arguments={"reference_id": second["reference_id"]},
                )

        brief = build_reference_brief(state.task, state, rid)
        state.artifacts["grounded_brief"] = brief
        return ReActDecision(
            thought=f"I have {len(claims_map)} verified reference(s) with verbatim findings in the Evidence Graph. Task complete.",
            final=brief.model_dump(),
        )

    @staticmethod
    def _paper_rank(paper: dict[str, Any], fetched: dict, claims_map: dict, prefer_verified: bool) -> float:
        pid = paper.get("arxiv_id") or paper.get("reference_id")
        text = f"{paper['title']} {paper['abstract']}".lower()
        score = len(paper["abstract"]) / 400.0
        for kw in ("agent", "multimodal", "reasoning", "benchmark", "search", "coding", "memory", "tool"):
            if kw in text:
                score += 1.0
        for kw in ("habit", "procrastinat", "motivation", "attention", "plasticity", "entanglement", "meta-analysis"):
            if kw in text:
                score += 1.0
        if "cited_by_count" in paper:
            score += min(2.0, paper["cited_by_count"] / 200.0)
            score += 2.0 if any(finding_strength(s) > 0 for s in _split_sentences(paper["abstract"])) else 0.0
        if paper.get("is_canonical"):
            score += 6.0
        if prefer_verified:
            if pid in fetched:
                score += 4.0
            if pid in claims_map:
                score += 4.0
        return score


def build_brief_from_state(state: ReActState, arxiv_id: str | None = None) -> ResearchBrief:
    fetched = state.artifacts.get("fetched", {})
    claims_map = dict(state.artifacts.get("claims", {}))
    relevance_map = state.artifacts.get("relevance", {})

    if arxiv_id is None:
        arxiv_id = (
            next(iter(claims_map.keys()), None)
            or next(iter(fetched.keys()), None)
            or next((p["arxiv_id"] for p in state.artifacts.get("papers", [])), None)
        )
    if arxiv_id is None:
        raise ValueError("Cannot build ResearchBrief without a fetched paper")

    paper = fetched.get(arxiv_id) or next(
        (p for p in state.artifacts.get("papers", []) if p["arxiv_id"] == arxiv_id),
        None,
    )
    if paper is None:
        raise ValueError(f"No paper metadata available for {arxiv_id}")
    if arxiv_id not in claims_map:
        claims_map[arxiv_id] = _extract_from_abstract(paper)
    claim_data = claims_map.get(arxiv_id, {"claims": [], "limitations": []})
    relevance = relevance_map.get(arxiv_id, {"score": 0.75, "audience_relevance": "Relevant to AI tool users."})
    claims = [VerifiedClaim(**c) for c in claim_data["claims"]]
    limitations = list(claim_data["limitations"])

    sources = [
        ResearchSource(
            url=paper["url"],
            title=paper["title"].rstrip("."),
            published=paper["published"],
            relevance=relevance["score"],
        )
    ]
    for other_id, other_claims in claims_map.items():
        if other_id == arxiv_id or len(sources) >= 5:
            continue
        other_paper = fetched.get(other_id) or next(
            (p for p in state.artifacts.get("papers", []) if p["arxiv_id"] == other_id),
            None,
        )
        if other_paper is None:
            continue
        other_rel = relevance_map.get(other_id, {"score": 0.70})
        sources.append(
            ResearchSource(
                url=other_paper["url"],
                title=other_paper["title"].rstrip("."),
                published=other_paper["published"],
                relevance=other_rel["score"],
            )
        )
        for c in other_claims["claims"]:
            if len(claims) < 8:
                claims.append(VerifiedClaim(**c))
        for lim in other_claims["limitations"]:
            if len(limitations) < 5 and lim not in limitations:
                limitations.append(lim)

    main_claim = claims[0].claim if claims else paper["abstract"][:180]
    clean_title = paper["title"].rstrip(".")
    hook = _make_hook(clean_title, main_claim, limitations)
    angles = _make_angles(clean_title, claims, limitations)

    primary_cat = paper["categories"][0] if paper["categories"] else "cs.AI"
    short_name = clean_title.split(":")[0].strip()
    if short_name.lower().startswith("from ") and " to " in short_name.lower():
        short_name = short_name.split(" to ", 1)[1]

    brief = ResearchBrief(
        topic=f"{clean_title} ({primary_cat})",
        title=f"{short_name[:55]}: What New AI Research Shows",
        summary=paper["abstract"][:650],
        sources=sources,
        verified_claims=claims,
        limitations=limitations,
        audience_relevance=relevance["audience_relevance"],
        content_angles=angles,
        suggested_hook=hook[:120],
        confidence=0.0,  # Set below, once the graph shows what is confirmed.
    )
    all_papers = {p["arxiv_id"]: p for p in state.artifacts.get("papers", [])}
    all_papers.update(fetched)
    graph = EvidenceGraph.from_artifacts(
        fetched=all_papers,
        claims_map=claims_map,
        relevance_map=relevance_map,
        sources_retrieved=len(state.artifacts.get("papers", [])),
    )
    graph.data.metrics.sources_verified = len(fetched) if fetched else (1 if arxiv_id in all_papers else 0)
    brief.evidence_graph = graph.data
    brief.evidence_metrics = graph.refresh_metrics()
    brief.confidence, brief.confidence_reasons = evidence_confidence(
        independent_sources=len(sources), corroborated=brief.evidence_metrics.corroborated_claims,
        contradicted=brief.evidence_metrics.contradicted_claims, judged=False,
    )
    return brief


def _make_hook(title: str, claim: str, limitations: list[str]) -> str:
    low = f"{title} {claim}".lower()
    if any(k in low for k in ("vibe-coding", "coding", "code", "software")):
        if "verif" in low:
            return "Can AI write code that is actually verified, not just tested?"
        return "Why does AI-generated code still fail in production?"
    if "multimodal" in low or "multi-image" in low or "image" in low:
        return "Can AI agents really reason across multiple images?"
    if "memory" in low or "context" in low:
        return "Can we give AI agents a longer, cheaper memory?"
    if "agent" in low:
        return "Why do AI agents still fail at complex tasks?"
    if "hallucin" in low or "reliab" in low:
        return "How reliable are AI answers when facts matter?"
    if limitations:
        return "What new AI research reveals about current AI limits"
    return "What does the latest AI research actually show?"


def _make_angles(title: str, claims: list[VerifiedClaim], limitations: list[str]) -> list[str]:
    short = title.split(":")[0][:50]
    if short.lower().startswith("from ") and " to " in short.lower():
        short = short.split(" to ", 1)[1]
    low = f"{title} {' '.join(c.claim for c in claims)}".lower()
    if any(k in low for k in ("coding", "code", "software")):
        return [
            "Why AI coding needs human-architected verification, not just tests",
            "How developers can audit AI-generated proofs and code",
            "Moving from vibe-coding to verified-coding in real projects",
        ]
    angles = [f"What {short} means for everyday AI users"]
    if limitations:
        angles.append("Why bigger models still struggle with multi-step reasoning")
    angles.append("How to test AI tools critically instead of trusting demos")
    return angles[:3]


def _apply_editorial(brief: ResearchBrief, final: dict[str, Any]) -> ResearchBrief:
    """Use the model's wording for title, hook and angles. Wording with a number the evidence lacks is dropped."""
    known = set(re.findall(r"\d+", " ".join([brief.topic, brief.summary, *(c.evidence for c in brief.verified_claims)])))

    def usable(value: Any) -> bool:
        texts = value if isinstance(value, list) else [value]
        return bool(texts) and all(
            isinstance(t, str) and t.strip() and set(re.findall(r"\d+", t)) <= known for t in texts
        )

    for name in ("title", "suggested_hook", "audience_relevance", "content_angles"):
        if usable(final.get(name)):
            try:
                brief = ResearchBrief.model_validate({**brief.model_dump(), name: final[name]})
            except ValidationError:
                continue  # Too long or too short: keep the generated wording.
    return brief


class ResearchAgent:
    def __init__(self, settings: Settings | None = None, *, allowed_sources: list[str] | None = None) -> None:
        """``allowed_sources`` limits discovery to these source names (an account's research profile); None = all."""
        self.settings = settings or get_settings()
        self.registry = ToolRegistry()
        self.registry.register(
            "search_arxiv",
            "Search recent AI papers on arXiv by keyword query, sorted by submission date.",
            ArxivSearchArgs,
            search_arxiv,
            timeout_seconds=25.0,
        )
        self.registry.register(
            "fetch_paper",
            "Fetch and verify canonical arXiv metadata and abstract for a specific arXiv ID.",
            FetchPaperArgs,
            fetch_paper,
            timeout_seconds=25.0,
        )
        self.registry.register(
            "extract_claims",
            "Extract claims and limitations directly supported by verbatim sentences of a fetched paper's abstract.",
            ExtractClaimsArgs,
            extract_claims,
            timeout_seconds=10.0,
        )
        self.registry.register(
            "search_references",
            "Search peer-reviewed scholarly literature (OpenAlex) across psychology, neuroscience, and science with abstracts and DOIs.",
            SearchReferencesArgs,
            search_references,
            timeout_seconds=25.0,
        )
        self.registry.register(
            "fetch_reference",
            "Fetch and verify canonical OpenAlex metadata and abstract for a specific reference ID.",
            FetchReferenceArgs,
            fetch_reference,
            timeout_seconds=25.0,
        )
        self.registry.register(
            "extract_reference_claims",
            "Extract verbatim findings and limitations from a fetched scholarly reference's abstract.",
            ExtractReferenceClaimsArgs,
            extract_reference_claims_tool,
            timeout_seconds=10.0,
        )
        self.registry.register(
            "assess_relevance",
            "Estimate audience appeal (0-1) of a fetched paper. It says nothing about whether the paper answers the topic.",
            AssessRelevanceArgs,
            assess_relevance,
            timeout_seconds=10.0,
        )
        source_registry = default_registry(self.settings)
        if allowed_sources is not None:
            source_registry = source_registry.subset(allowed_sources)
        self.discovery = DiscoveryToolkit(self.settings, registry=source_registry)
        self.registry.register(
            "discover",
            "Search several independent sources at once, merge duplicates, and report which research questions are still "
            f"open. Sources: {self.discovery.registry.describe()}.",
            DiscoverArgs,
            self.discovery.discover,
            # Above DiscoveryExecutor.total_timeout plus one model call that may wait out a rate limit.
            timeout_seconds=120.0,
        )
        self.registry.register(
            "extract_evidence",
            "Extract verbatim findings and limitations from up to 5 discovered papers in one call.",
            ExtractEvidenceArgs,
            self.discovery.extract_evidence,
            timeout_seconds=90.0,
        )
        self.policy = ResearchOfflinePolicy(max_iterations=8)
        self.engine = ReActEngine(
            self.registry,
            self.settings,
            policy=self.policy,
            final_check=self.discovery.final_check,
            max_wall_seconds=240.0,  # Screening papers and judging claims adds model calls to each step.
        )
        # Comparing findings needs every claim of a 5-paper extraction in view, and none of them cut short.
        self.engine.observations.max_observation_chars = 9000

    async def _conclude(
        self, task: str, report: DiscoveryReport, confidence: float | None, stop_reason: str | None
    ) -> DiscoveryReport:
        """Synthesis, independent audit and the controller's decision, stored with the evidence they judge."""
        questions = question_outcomes(report)
        # After a provider failure no further model call is made: the synthesis is assembled from the evidence only.
        llm = None if self.discovery.model_failed else self.engine.llm
        synthesis = await synthesize(llm, task, report, questions)
        audit = audit_research(report, synthesis, questions, confidence)
        decision = ResearchController.decide(report, stop_reason, audit)
        self.discovery._emit("research.synthesis_ready", {
            "written_by": synthesis.written_by, "direct_answer": [s.model_dump() for s in synthesis.direct_answer],
            "rejected": [r.model_dump() for r in synthesis.rejected], "cannot_establish": synthesis.cannot_establish,
        })
        self.discovery._emit("research.audit_completed", audit.model_dump())
        return report.model_copy(update={
            "synthesis": synthesis.model_dump(mode="json"), "audit": audit.model_dump(mode="json"),
            "decision": decision.model_dump(mode="json"),
        })

    async def run(
        self,
        task: str,
        max_iterations: int = 8,
        *,
        on_event: ReActEventCallback | None = None,
        cancel_check: CancelCheck | None = None,
        objectives: str | None = None,
    ) -> ResearchResponse:
        """Run the investigation and record which provider actually answered each model call.

        Recording only observes: the research itself is ``_run``, unchanged. The usage is attached to the response
        and the discovery report, and sent as a ``research.provider_usage`` event, also when the run fails.
        """
        with record_provider_calls() as ledger:
            try:
                response = await self._run(task, max_iterations, on_event=on_event, cancel_check=cancel_check,
                                           objectives=objectives)
            finally:
                usage = ledger.report()
                if on_event is not None:
                    try:
                        on_event("research.provider_usage", {"agent_name": "ResearchAgent", **usage})
                    except Exception:  # noqa: BLE001 - a broken listener must not hide the run's result or error
                        logger.exception("Research event listener failed for research.provider_usage")
        update: dict[str, Any] = {"provider_usage": usage}
        if response.discovery is not None:
            update["discovery"] = {**response.discovery, "provider_usage": usage}
        return response.model_copy(update=update)

    async def _run(
        self,
        task: str,
        max_iterations: int,
        *,
        on_event: ReActEventCallback | None,
        cancel_check: CancelCheck | None,
        objectives: str | None,
    ) -> ResearchResponse:
        self.engine.max_iterations = max_iterations
        self.policy.max_iterations = max_iterations
        self.discovery.on_event = on_event
        try:
            state = await self.engine.run(
                agent_name="ResearchAgent",
                task=task,
                initial_artifacts={"objectives": objectives.strip()} if objectives and objectives.strip() else None,
                on_event=on_event,
                cancel_check=cancel_check,
            )
            final = state.artifacts.get("final") or {}
            discovery = None
            provider_error = state.artifacts.get("provider_error")
            # The provider failed mid-run: keep and report what was gathered, without asking the model again.
            self.discovery.model_failed = provider_error is not None
            # Every run led by a model is judged the same way, whichever tools it used.
            if "discovery" in state.artifacts or ("grounded_brief" not in state.artifacts and self.engine.llm.available):

                def provider_failed(exc: ProviderError) -> dict[str, Any]:
                    """The provider failed while the gathered evidence was being judged, after the ReAct loop had
                    stopped (live: a DNS outage after the time limit). Keep the evidence and stop asking the model."""
                    state.artifacts["provider_error"] = exc.details()
                    state.stop_reason = "provider_failure"
                    self.discovery.model_failed = True
                    return exc.details()

                try:
                    try:
                        brief, report = await self.discovery.build_brief(state, final)
                    except ProviderError as exc:
                        provider_error = provider_failed(exc)
                        brief, report = await self.discovery.build_brief(state, final)
                except ValueError as exc:
                    if provider_error is not None:
                        raise LLMFailureError(
                            f"The model provider failed before any evidence was extracted for {state.task!r} "
                            f"({provider_error['category']}, HTTP {provider_error['status']}): {provider_error['message']}"
                        ) from exc
                    errors = [s.observation[:300] for s in state.steps if s.status == "error"]
                    raise RuntimeError(
                        f"Research found no usable evidence for {state.task!r}: {exc}."
                        + (f" Last tool error: {errors[-1]}" if errors else "")
                    ) from exc
                synthesis_error: dict[str, Any] | None = None
                try:
                    concluded = await self._conclude(state.task, report, brief.confidence, state.stop_reason)
                except ProviderError as exc:
                    if provider_error is not None:
                        raise  # Unreachable: after a provider failure _conclude makes no model call.
                    # Only the summary's wording failed. Every claim had been judged and the completion check had run
                    # (live, 23 Dec 2026: all five criteria held, then a location refusal hit the summary and the
                    # whole investigation read as "pending evaluation"). The verdict stands; the summary quotes the
                    # verified claims, and the failure is recorded and shown, never hidden.
                    synthesis_error = exc.details()
                    self.discovery.model_failed = True
                    self.discovery._emit("agent.provider_failed", {"stage": "synthesis", **synthesis_error})
                    concluded = await self._conclude(state.task, report, brief.confidence, state.stop_reason)
                    decision = dict(concluded.decision or {})
                    decision["reasons"] = [*decision.get("reasons", []),
                                           f"Summary wording unavailable ({synthesis_error['provider']} "
                                           f"{synthesis_error['category']}): the direct answer quotes the verified claims."]
                    concluded = concluded.model_copy(update={"synthesis_error": synthesis_error, "decision": decision})
                report = concluded
                if provider_error is not None:
                    report = report.model_copy(update={"provider_error": provider_error})
                discovery = report.model_dump(mode="json")
                brief = _apply_editorial(brief, final)
        finally:
            self.discovery.on_event = None
        if discovery is None and "grounded_brief" in state.artifacts:
            brief = state.artifacts["grounded_brief"]
        elif discovery is None:
            # Never take sources or claims from a model-written final: only what the tools fetched is evidence.
            papers, references = state.artifacts.get("papers"), state.artifacts.get("references")
            wants_arxiv = is_arxiv_task(state.task)
            if (papers and wants_arxiv) or (not references and (papers or wants_arxiv)):
                try:
                    brief = build_brief_from_state(state)
                except ValueError as exc:
                    raise RuntimeError(f"Research found no arXiv paper about {state.task!r}.") from exc
            else:
                try:
                    brief = build_reference_brief(state.task, state)
                except ValueError as exc:
                    errors = [str(s.observation)[:300] for s in state.steps if s.status == "error"]
                    hint = ""
                    if any("429" in e for e in errors):
                        hint = " OpenAlex is rate-limiting this network; set OPENALEX_API_KEY (free) or retry later."
                    raise RuntimeError(
                        f"Research found no verifiable reference for {state.task!r}.{hint}"
                        + (f" Last tool error: {errors[-1]}" if errors else "")
                    ) from exc
            brief = _apply_editorial(brief, final)

        trace = [
            {
                "step": s.index,
                "thought": s.thought,
                "action": s.action,
                "arguments": s.arguments,
                "observation": s.observation,
                "status": s.status,
                "latency_ms": s.latency_ms,
            }
            for s in state.steps
        ]
        return ResearchResponse(
            brief=brief,
            stop_reason=state.stop_reason or "unknown",
            iterations=state.iterations,
            trace=trace,
            evidence_metrics=brief.evidence_metrics,
            discovery=discovery,
        )
