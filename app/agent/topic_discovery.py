import asyncio
import csv
import json
import re
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.agent.audience_intelligence import (
    EDITORIAL_IDENTITY,
    PILLAR_TARGETS,
    AudienceIntelligence,
)
from app.agent.reference_sources import EVERGREEN_TOPICS
from app.agent.topic_signals import (
    EvidenceProbe,
    PastTopics,
    SignalCache,
    abstract_snippet,
    depth_bonus,
    evidence_probe,
    search_recent_preprints,
    search_recent_works,
    wikipedia_curiosity,
)
from app.config import Settings, get_settings
from app.schemas import AudienceAssessment, ContentPillar, TopicCandidate, TrendSignal

logger = logging.getLogger(__name__)
EVIDENCE_PROBES = 12  # Most shortlist candidates checked for evidence depth in one discovery.

TRUSTED_FEEDS: list[dict[str, str]] = [
    {
        "name": "nasa_science",
        "url": "https://www.nasa.gov/rss/dyn/breaking_news.rss",
        "pillar": ContentPillar.SCIENCE_DISCOVERIES.value,
    },
    {
        "name": "phys_org",
        "url": "https://phys.org/rss-feed/",
        "pillar": ContentPillar.SCIENCE_DISCOVERIES.value,
    },
]

SCIENCE_TECH_KEYWORDS = (
    "ai", "artificial intelligence", "robot", "quantum", "brain", "space", "nasa",
    "climate", "ocean", "gene", "battery", "chip", "neuro", "memory", "sleep",
    "habit", "psycholog", "study", "discover", "researchers", "scientists",
)


class TopicDiscovery:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.audience = AudienceIntelligence(self.settings)
        self.signal_cache = SignalCache(self.settings.output_dir / ".discovery_cache" / "signals",
                                        self.settings.discovery_cache_hours)

    async def discover(
        self,
        pillar: ContentPillar | None = None,
        limit: int = 6,
        include_live: bool = True,
        trend_signals: list[TrendSignal] | None = None,
        pillar_weights: dict[ContentPillar, float] | None = None,
        hook_prior: dict[str, float] | None = None,
        fetch_feeds: bool = False,
    ) -> list[TopicCandidate]:
        pillar = pillar or self.focus_pillar
        signals = trend_signals if trend_signals is not None else self.load_trend_signals()
        candidates: list[TopicCandidate] = self._evergreen_candidates(pillar)
        live_signals = include_live and self.settings.discovery_live_signals

        if include_live:
            wiki_wanted = live_signals and pillar in (None, ContentPillar.AI_TECHNOLOGY_FUTURE)
            *live_results, wiki = await asyncio.gather(
                self._live_openalex(pillar),
                self._live_arxiv(pillar),
                self._live_feeds(pillar) if fetch_feeds else asyncio.sleep(0, result=[]),
                self._wikipedia_signals() if wiki_wanted else asyncio.sleep(0, result=[]),
                return_exceptions=True,
            )
            for batch in live_results:
                if isinstance(batch, list):
                    candidates.extend(batch)
            if isinstance(wiki, list):
                signals = [*signals, *wiki]
            elif isinstance(wiki, BaseException):
                logger.info("Wikipedia curiosity signals unavailable: %s", wiki)

        for sig in signals:
            candidates.append(
                TopicCandidate(
                    topic=sig.keyword,
                    pillar=pillar or ContentPillar.AI_TECHNOLOGY_FUTURE,
                    source_kind="trend_signal",
                    source_urls=[sig.url] if sig.url else [],
                    evidence_hint=f"Trend signal from {sig.source} ({sig.metric}={sig.value}); requires factual research.",
                    requires_research=True,
                    trend_signal=sig,
                    research_query=sig.keyword,
                )
            )

        deduped = self._deduplicate(candidates)
        if not self.settings.discovery_allow_repeats:
            deduped = self._drop_repeats(deduped)
        weights = pillar_weights or PILLAR_TARGETS
        for cand in deduped:
            assessment = self.audience.assess_offline(
                cand.topic,
                trend_signals=[cand.trend_signal] if cand.trend_signal else signals,
                pillar_hint=cand.pillar,
            )
            if not cand.requires_research and cand.evidence_hint:
                assessment = assessment.model_copy(update={"evidence_score": 6.0})
            cand.assessment = assessment

        ranked = self._rank(deduped, weights, hook_prior or {})
        if live_signals:
            ranked = await self._check_evidence(ranked, limit, weights, hook_prior or {})
        return ranked[:limit]

    @property
    def focus_pillar(self) -> ContentPillar | None:
        """The pillar searched when none is asked for; None means the three-pillar mix."""
        focus = (self.settings.content_focus or "").strip().lower()
        if focus in ("", "all"):
            return None
        try:
            return ContentPillar(focus)
        except ValueError:
            raise ValueError(f"CONTENT_FOCUS={focus!r} is not a pillar; use one of "
                             f"{', '.join(p.value for p in ContentPillar)} or 'all'.") from None

    async def _wikipedia_signals(self) -> list[TrendSignal]:
        return await wikipedia_curiosity(cache=self.signal_cache, contact=self.settings.wikimedia_contact)

    async def _evidence_probe(self, research_query: str) -> EvidenceProbe | None:
        return await evidence_probe(research_query, cache=self.signal_cache)

    def _drop_repeats(self, candidates: list[TopicCandidate]) -> list[TopicCandidate]:
        past = PastTopics(self.settings.output_dir)
        kept = []
        for cand in candidates:
            run_id = past.covered_by(cand.topic)
            if run_id:
                logger.info("Skipping %r: already produced in %s", cand.topic, run_id)
            else:
                kept.append(cand)
        return kept

    async def _check_evidence(
        self,
        ranked: list[TopicCandidate],
        limit: int,
        weights: dict[ContentPillar, float],
        hook_prior: dict[str, float],
    ) -> list[TopicCandidate]:
        """Probe the top of the shortlist; drop topics with no citable evidence, reward deep evidence.

        The probe searches each candidate's research_query (scholarly keywords), never its display wording. A
        candidate that is itself a paper has no research_query: it is a source already and is not dropped. A failed
        probe leaves the depth unknown (None) and keeps the topic: an outage is not missing evidence.
        """
        probed = ranked[: min(len(ranked), max(limit * 2, limit + 2), EVIDENCE_PROBES)]
        gate = asyncio.Semaphore(3)

        async def probe(cand: TopicCandidate) -> None:
            if not cand.research_query:
                return
            async with gate:
                result = await self._evidence_probe(cand.research_query)
            if result is not None:
                cand.evidence_depth, cand.evidence_examples = result.count, result.examples

        await asyncio.gather(*(probe(c) for c in probed))
        for cand in probed:
            if cand.evidence_depth == 0:
                logger.info("Dropping %r: no cited work with an abstract was found", cand.topic)
        kept = [c for c in probed if c.evidence_depth != 0]
        return self._rank(kept, weights, hook_prior) + ranked[len(probed):]

    def _evergreen_candidates(self, pillar: ContentPillar | None) -> list[TopicCandidate]:
        out: list[TopicCandidate] = []
        for entry in EVERGREEN_TOPICS:
            if pillar and entry["pillar"] != pillar:
                continue
            is_paper_based = bool(entry.get("arxiv_query") or entry.get("query"))
            out.append(
                TopicCandidate(
                    topic=entry["topic"],
                    pillar=entry["pillar"],
                    source_kind="established_curriculum",
                    source_urls=[],
                    evidence_hint=(
                        f"{entry['attribution']}: {entry['takeaway']}"
                        if not is_paper_based
                        else f"Live scholarly search: {entry.get('arxiv_query') or entry.get('query')}"
                    ),
                    requires_research=True,
                    research_query=entry.get("query") or entry.get("arxiv_query") or None,
                )
            )
        return out

    async def _live_openalex(self, pillar: ContentPillar | None) -> list[TopicCandidate]:
        # One subject per query: title-and-abstract matching needs every word, so mixed queries find nothing.
        queries: list[tuple[str, ContentPillar]] = [
            ("habit formation", ContentPillar.PSYCHOLOGY_DISCIPLINE),
            ("working memory learning", ContentPillar.PSYCHOLOGY_DISCIPLINE),
            ("adult neuroplasticity", ContentPillar.SCIENCE_DISCOVERIES),
            ("exoplanet atmosphere", ContentPillar.SCIENCE_DISCOVERIES),
            ("large language model hallucination", ContentPillar.AI_TECHNOLOGY_FUTURE),
            ("artificial intelligence energy consumption", ContentPillar.AI_TECHNOLOGY_FUTURE),
            ("humanoid robot learning", ContentPillar.AI_TECHNOLOGY_FUTURE),
            ("AI generated text detection", ContentPillar.AI_TECHNOLOGY_FUTURE),
        ]
        if pillar:
            queries = [(q, p) for q, p in queries if p == pillar]
        out: list[TopicCandidate] = []
        for query, target_pillar in queries:
            try:
                works = await search_recent_works(query, 2, cache=self.signal_cache)
            except Exception as exc:  # noqa: BLE001 - one failed query never stops discovery
                logger.info("OpenAlex discovery query %r failed: %s", query, type(exc).__name__)
                continue
            for w in works:
                title = w["title"].rstrip(".")
                if not title or len(title) > 220:
                    continue
                out.append(
                    TopicCandidate(
                        topic=title,
                        pillar=target_pillar,
                        source_kind="scholarly_openalex",
                        source_urls=[w["url"]],
                        evidence_hint=(f"{w.get('venue') or 'Peer-reviewed work'} ({w.get('published', '')[:4]}), "
                                       f"cited {w.get('cited_by_count', 0)} times. Finding: "
                                       f"{abstract_snippet(w.get('abstract', ''))}")[:600],
                        requires_research=True,
                    )
                )
        return out

    async def _live_arxiv(self, pillar: ContentPillar | None) -> list[TopicCandidate]:
        if pillar and pillar != ContentPillar.AI_TECHNOLOGY_FUTURE:
            return []
        try:
            # The newest cs.AI preprints by date were mostly far from reel material (compiler bug detection, defeasible
            # responsibility logic); a keyword search on AI agents stays relevant, paced and cached.
            papers = await search_recent_preprints("AI agents reasoning", 4, cache=self.signal_cache)
        except Exception as exc:  # noqa: BLE001 - one failed source never stops discovery
            logger.info("arXiv discovery failed: %s", type(exc).__name__)
            return []
        return [
            TopicCandidate(
                topic=p["title"].rstrip("."),
                pillar=ContentPillar.AI_TECHNOLOGY_FUTURE,
                source_kind="arxiv",
                source_urls=[p["url"]],
                evidence_hint=(f"Recent arXiv preprint ({p['published']}), not peer reviewed. Finding: "
                               f"{abstract_snippet(p.get('abstract', ''))}")[:600],
                requires_research=True,
            )
            for p in papers
        ]

    async def _live_feeds(self, pillar: ContentPillar | None) -> list[TopicCandidate]:
        out: list[TopicCandidate] = []
        headers = {"User-Agent": "AgentOs-TopicDiscovery/3.0 (educational content research)"}
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            for feed in TRUSTED_FEEDS:
                feed_pillar = ContentPillar(feed["pillar"])
                if pillar and feed_pillar != pillar:
                    continue
                try:
                    resp = await client.get(feed["url"], headers=headers)
                    resp.raise_for_status()
                    root = ET.fromstring(resp.text)
                except Exception:
                    continue
                items = root.findall(".//item")[:15]
                for item in items:
                    title = (item.findtext("title") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    desc = re.sub(r"<[^>]+>", "", item.findtext("description") or "").strip()
                    low = f"{title} {desc}".lower()
                    if not title or not any(k in low for k in SCIENCE_TECH_KEYWORDS):
                        continue
                    out.append(
                        TopicCandidate(
                            topic=title[:240],
                            pillar=feed_pillar,
                            source_kind=f"publication_{feed['name']}",
                            source_urls=[link] if link.startswith("http") else [],
                            evidence_hint=f"Reported by {feed['name']}: {desc[:220]}",
                            requires_research=True,
                        )
                    )
                    if len(out) >= 8:
                        return out
        return out

    @staticmethod
    def _deduplicate(candidates: list[TopicCandidate]) -> list[TopicCandidate]:
        seen: set[str] = set()
        unique: list[TopicCandidate] = []
        for cand in candidates:
            key = re.sub(r"[^a-z0-9]+", " ", cand.topic.lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            unique.append(cand)
        return unique

    @staticmethod
    def _rank(
        candidates: list[TopicCandidate],
        pillar_weights: dict[ContentPillar, float],
        hook_prior: dict[str, float],
    ) -> list[TopicCandidate]:
        target_share = pillar_weights or PILLAR_TARGETS
        max_target = max(target_share.values()) if target_share else 1.0

        def score(c: TopicCandidate) -> float:
            a: AudienceAssessment | None = c.assessment
            if a is None:
                return 0.0
            base = 0.65 * a.audience_score + 0.25 * a.evidence_score + 2.0 * a.confidence
            if a.trend_relevance is not None:
                base += 0.6
            if c.source_kind == "established_curriculum":
                base += 0.8
            if a.evidence_gap:
                base -= 0.4
            pillar_boost = (target_share.get(c.pillar, 0.25) / max_target) * 0.9
            hook_boost = hook_prior.get(a.hook_type.value, 0.0)
            return base + pillar_boost + hook_boost + depth_bonus(c.evidence_depth)

        return sorted(candidates, key=score, reverse=True)

    def load_trend_signals(self, path: Path | None = None) -> list[TrendSignal]:
        candidates = [path] if path else [
            Path("data/trends.json"),
            Path("data/trends.csv"),
            self.settings.output_dir / "trends.json",
            self.settings.output_dir / "trends.csv",
        ]
        for file_path in candidates:
            if file_path and file_path.exists():
                try:
                    return parse_trend_file(file_path)
                except Exception:
                    continue
        return []


def parse_trend_file(path: Path) -> list[TrendSignal]:
    now = datetime.now(timezone.utc).isoformat()
    signals: list[TrendSignal] = []
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("trends", [])
        for row in rows:
            if not isinstance(row, dict) or not row.get("keyword"):
                continue
            signals.append(
                TrendSignal(
                    keyword=str(row["keyword"])[:120],
                    source=str(row.get("source") or "manual_import")[:80],
                    metric=str(row.get("metric") or "manual_score")[:60],
                    value=float(row.get("value", 50.0)),
                    captured_at=str(row.get("captured_at") or now),
                    url=row.get("url"),
                )
            )
    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                normalized = {k.strip().lower().replace(" ", "_"): v for k, v in row.items() if k}
                keyword = normalized.get("keyword") or normalized.get("topic") or normalized.get("query")
                if not keyword:
                    continue
                signals.append(
                    TrendSignal(
                        keyword=keyword[:120],
                        source=(normalized.get("source") or "manual_csv")[:80],
                        metric=(normalized.get("metric") or "manual_score")[:60],
                        value=float(normalized.get("value") or normalized.get("score") or 50.0),
                        captured_at=normalized.get("captured_at") or now,
                        url=normalized.get("url") or None,
                    )
                )
    return signals
