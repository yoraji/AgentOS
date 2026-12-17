import difflib
import re
from typing import Any

from app.schemas import (
    EvidenceEdge,
    EvidenceGraphData,
    EvidenceMetrics,
    EvidenceNode,
    EvidenceNodeType,
    EvidenceRelation,
    ResearchBrief,
    StatementVerification,
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
    "this", "that", "it", "as", "by", "with", "from", "at", "be", "can", "could", "will",
    "would", "should", "their", "they", "them", "we", "our", "you", "your", "into", "than",
}

POSITIVE_CAPABILITY_CUES = {
    "solve", "solves", "solved", "master", "masters", "accurate", "accurately", "perfect",
    "perfectly", "eliminates", "eliminate", "guarantees", "guaranteed", "always succeeds",
    "fully reliable", "outperforms humans", "without errors", "flawless",
}

NEGATION_CUES = {
    "not", "no", "never", "cannot", "can't", "fails", "fail", "failure", "failures",
    "without", "lack", "lacks", "shallow", "degradation", "limitations", "limitation",
    "struggle", "struggles", "preventing", "avoid", "avoiding",
}

FRAMING_MARKERS = (
    "according to",
    "a new arxiv paper",
    "think of it",
    "think of ",
    "imagine ",
    "picture this",
    "suppose ",
    "follow for",
    "always check",
    "don't just",
    "do not just",
    "test ai",
    "if you use ai",
)

FAILURE_CUES = {"fails", "fail", "failure", "failures", "shallow", "degradation", "struggle", "struggles", "cannot"}

IMPERATIVE_STARTS = {
    "make", "start", "try", "shrink", "replace", "write", "review", "protect", "test",
    "check", "close", "follow", "give", "keep", "use", "build", "set", "ask", "take",
    "repeat", "summarize", "put", "limit", "avoid", "stop", "choose", "focus", "practice",
    "break", "turn", "pick", "schedule", "plan", "track", "notice", "remember", "don't",
    "miss",
}

EMPIRICAL_CLAIM_VERBS = {
    "cure", "cures", "causes", "cause", "proves", "prove", "proven", "increases", "boosts",
    "prevents", "treats", "heals", "guarantees", "doubles", "triples",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in _normalize(text).split() if t not in STOPWORDS and len(t) > 2}


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?%?", text))


def _has_negation(text: str) -> bool:
    words = set(_normalize(text).split())
    return bool(words & NEGATION_CUES)


def _polarity_conflict(statement: str, evidence: str) -> bool:
    low_stmt = statement.lower()
    if not any(cue in low_stmt for cue in POSITIVE_CAPABILITY_CUES):
        return False
    stmt_words = set(_normalize(statement).split())
    ev_words = set(_normalize(evidence).split())
    stmt_reports_failure = bool(stmt_words & FAILURE_CUES) and not any(
        p in low_stmt for p in ("eliminate", "without", "no more", "reduce", "prevent", "fix")
    )
    return bool(ev_words & FAILURE_CUES) and not stmt_reports_failure


class EvidenceGraph:
    def __init__(self, data: EvidenceGraphData | None = None) -> None:
        self.data = data or EvidenceGraphData()
        self._statement_support: dict[str, float] = {}
        self._statement_urls: dict[str, set[str]] = {}

    @classmethod
    def from_research_brief(
        cls,
        brief: ResearchBrief,
        sources_retrieved: int | None = None,
        sources_verified: int | None = None,
    ) -> "EvidenceGraph":
        if brief.evidence_graph is not None:
            graph = cls(brief.evidence_graph.model_copy(deep=True))
            if sources_retrieved is not None:
                graph.data.metrics.sources_retrieved = sources_retrieved
            if sources_verified is not None:
                graph.data.metrics.sources_verified = sources_verified
            graph._reindex_statements()
            return graph

        graph = cls()
        for idx, src in enumerate(brief.sources):
            graph.add_node(
                EvidenceNode(
                    id=f"src:{idx}",
                    node_type=EvidenceNodeType.SOURCE,
                    text=f"{src.title}. {brief.summary}" if idx == 0 else src.title,
                    source_url=src.url,
                    metadata={"published": src.published, "relevance": src.relevance},
                )
            )

        url_to_src = {src.url: f"src:{i}" for i, src in enumerate(brief.sources)}
        for idx, claim in enumerate(brief.verified_claims):
            cid = f"claim:{idx}"
            src_id = url_to_src.get(claim.source_url, "src:0")
            if src_id not in graph.data.nodes:
                graph.add_node(
                    EvidenceNode(
                        id=src_id,
                        node_type=EvidenceNodeType.SOURCE,
                        text=claim.source_url,
                        source_url=claim.source_url,
                    )
                )
                url_to_src[claim.source_url] = src_id
            graph.add_node(
                EvidenceNode(
                    id=cid,
                    node_type=EvidenceNodeType.CLAIM,
                    text=claim.claim,
                    source_url=claim.source_url,
                    metadata={"kind": claim.kind, "evidence": claim.evidence},
                )
            )
            graph.add_edge(src_id, cid, EvidenceRelation.REPORTS, 1.0, claim.evidence)

        primary_src = "src:0"
        for idx, lim in enumerate(brief.limitations):
            lid = f"lim:{idx}"
            graph.add_node(
                EvidenceNode(
                    id=lid,
                    node_type=EvidenceNodeType.LIMITATION,
                    text=lim,
                    source_url=brief.sources[0].url,
                )
            )
            graph.add_edge(primary_src, lid, EvidenceRelation.REPORTS, 1.0, lim)
            linked_any = False
            for idx_c in range(len(brief.verified_claims)):
                cid = f"claim:{idx_c}"
                sim = graph._similarity(lim, graph.data.nodes[cid].text)
                if sim >= 0.15:
                    graph.add_edge(lid, cid, EvidenceRelation.LIMITS, round(sim, 3), lim)
                    linked_any = True
            if not linked_any and brief.verified_claims:
                graph.add_edge(lid, "claim:0", EvidenceRelation.LIMITS, 0.20, lim)

        graph._link_corroborations()
        graph.data.metrics.sources_retrieved = sources_retrieved if sources_retrieved is not None else len(brief.sources)
        graph.data.metrics.sources_verified = sources_verified if sources_verified is not None else len(brief.sources)
        graph.refresh_metrics()
        return graph

    @classmethod
    def from_artifacts(
        cls,
        fetched: dict[str, dict[str, Any]],
        claims_map: dict[str, dict[str, Any]],
        relevance_map: dict[str, dict[str, Any]],
        sources_retrieved: int,
    ) -> "EvidenceGraph":
        graph = cls()
        ordered_ids = list(claims_map.keys()) or list(fetched.keys())
        for idx, arxiv_id in enumerate(ordered_ids):
            paper = fetched.get(arxiv_id) or {}
            url = paper.get("url", arxiv_id)
            sid = f"src:{idx}"
            graph.add_node(
                EvidenceNode(
                    id=sid,
                    node_type=EvidenceNodeType.SOURCE,
                    text=f"{paper.get('title', '')}. {paper.get('abstract', '')}".strip(". "),
                    source_url=url,
                    metadata={
                        "arxiv_id": arxiv_id,
                        "published": paper.get("published"),
                        "relevance": relevance_map.get(arxiv_id, {}).get("score", 0.75),
                    },
                )
            )
            cdata = claims_map.get(arxiv_id, {})
            for cidx, claim in enumerate(cdata.get("claims", [])):
                cid = f"claim:{len([n for n in graph.data.nodes.values() if n.node_type == EvidenceNodeType.CLAIM])}"
                graph.add_node(
                    EvidenceNode(
                        id=cid,
                        node_type=EvidenceNodeType.CLAIM,
                        text=claim["claim"],
                        source_url=url,
                        metadata={"kind": claim.get("kind", "capability"), "evidence": claim.get("evidence", claim["claim"])},
                    )
                )
                graph.add_edge(sid, cid, EvidenceRelation.REPORTS, 1.0, claim.get("evidence", ""))
            for lim in cdata.get("limitations", []):
                lid = f"lim:{len([n for n in graph.data.nodes.values() if n.node_type == EvidenceNodeType.LIMITATION])}"
                graph.add_node(
                    EvidenceNode(id=lid, node_type=EvidenceNodeType.LIMITATION, text=lim, source_url=url)
                )
                graph.add_edge(sid, lid, EvidenceRelation.REPORTS, 1.0, lim)
                same_source_claims = [
                    n for n in graph.data.nodes.values()
                    if n.node_type == EvidenceNodeType.CLAIM and n.source_url == url
                ]
                for claim_node in same_source_claims:
                    sim = graph._similarity(lim, claim_node.text)
                    if sim >= 0.12:
                        graph.add_edge(lid, claim_node.id, EvidenceRelation.LIMITS, round(sim, 3), lim)

        graph._link_corroborations()
        graph.data.metrics.sources_retrieved = sources_retrieved
        graph.data.metrics.sources_verified = len(fetched)
        graph.refresh_metrics()
        return graph

    def add_node(self, node: EvidenceNode) -> None:
        self.data.nodes[node.id] = node

    def add_edge(self, source_id: str, target_id: str, relation: EvidenceRelation, score: float, evidence: str = "") -> None:
        edge = EvidenceEdge(
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            score=max(0.0, min(1.0, score)),
            evidence=evidence,
        )
        if edge not in self.data.edges:
            self.data.edges.append(edge)

    def _link_corroborations(self) -> None:
        claims = [n for n in self.data.nodes.values() if n.node_type == EvidenceNodeType.CLAIM]
        for i, a in enumerate(claims):
            for b in claims[i + 1:]:
                if a.source_url == b.source_url:
                    continue
                sim = self._similarity(a.text, b.text)
                if sim >= 0.38 and _has_negation(a.text) == _has_negation(b.text):
                    self.add_edge(a.id, b.id, EvidenceRelation.CORROBORATES, round(sim, 3))
                    self.add_edge(b.id, a.id, EvidenceRelation.CORROBORATES, round(sim, 3))

    def verify_statement(self, sentence: str, beat_type: str | None = None) -> StatementVerification:
        stmt_id = f"stmt:{len(self._statement_support)}"
        low = sentence.lower()
        stmt_numbers = _numbers(sentence)
        is_question_hook = (
            sentence.strip().endswith("?") or (beat_type == "hook" and len(sentence.split()) <= 14)
        ) and not stmt_numbers
        is_connector = len(sentence.split()) <= 6 and not stmt_numbers and not sentence.strip().endswith("?")
        words = _normalize(sentence).split()
        is_prescriptive = (
            beat_type == "takeaway"
            and not stmt_numbers
            and bool(words)
            and words[0] in IMPERATIVE_STARTS
            and not (set(words) & EMPIRICAL_CLAIM_VERBS)
            and not any(k in low for k in ("study", "studies", "research", "scientists", "percent", "%"))
        )
        is_framing = (
            any(m in low for m in FRAMING_MARKERS) or is_question_hook or is_connector or is_prescriptive
        ) and not stmt_numbers

        candidates = [
            n for n in self.data.nodes.values()
            if n.node_type in (EvidenceNodeType.CLAIM, EvidenceNodeType.LIMITATION, EvidenceNodeType.SOURCE)
        ]
        if "second study" in low or "second paper" in low:
            candidates = [n for n in candidates if n.id != "claim:0" and n.id != "src:0"]
        elif "first study" in low or "first paper" in low:
            candidates = [n for n in candidates if n.id not in ("src:1",) and not n.id.startswith("claim:") or n.id == "claim:0"]

        best_node: EvidenceNode | None = None
        best_score = 0.0
        best_reason = "No supporting evidence found in graph."

        for node in candidates:
            evidence_text = node.metadata.get("evidence", node.text)
            node_numbers = _numbers(evidence_text) | _numbers(node.text)
            missing_nums = stmt_numbers - node_numbers
            if missing_nums:
                continue
            if _polarity_conflict(sentence, evidence_text):
                self.add_edge(node.id, stmt_id, EvidenceRelation.REFUTES, 0.9, evidence_text)
                continue

            if node.node_type == EvidenceNodeType.SOURCE and not is_framing:
                continue
            if is_framing:
                score = 0.82
            else:
                sim = self._similarity(sentence, evidence_text)
                if stmt_numbers and stmt_numbers <= node_numbers and sim >= 0.25:
                    sim = min(0.99, sim + 0.15)
                score = sim

            if score > best_score:
                best_score = score
                best_node = node

        if best_node is None:
            if stmt_numbers:
                best_reason = f"Numbers {sorted(stmt_numbers)} not present in any matching source node."
            else:
                best_reason = "No graph evidence entails this statement."
            supported = False
            score = 0.0
        else:
            threshold = 0.80 if is_framing else 0.38
            supported = best_score >= threshold
            score = best_score
            if supported:
                if is_prescriptive:
                    best_reason = "Prescriptive takeaway advice (framing, not an empirical claim)."
                else:
                    best_reason = f"Supported by {best_node.id} (similarity {score:.2f})."

        supporting_ids: list[str] = []
        corroborating_urls: set[str] = set()
        if supported and best_node is not None:
            supporting_ids.append(best_node.id)
            if best_node.source_url:
                corroborating_urls.add(best_node.source_url)
            self.add_edge(best_node.id, stmt_id, EvidenceRelation.SUPPORTS, round(score, 3), best_node.text[:200])
            for edge in self.data.edges:
                if edge.source_id == best_node.id and edge.relation == EvidenceRelation.CORROBORATES and edge.score >= 0.38:
                    other = self.data.nodes.get(edge.target_id)
                    if other and other.source_url:
                        corroborating_urls.add(other.source_url)
                        supporting_ids.append(other.id)
            if len(corroborating_urls) > 1:
                score = min(0.99, score + 0.05)
                best_reason += f" Corroborated by {len(corroborating_urls)} independent sources."

        self.data.nodes[stmt_id] = EvidenceNode(
            id=stmt_id,
            node_type=EvidenceNodeType.STATEMENT,
            text=sentence,
            metadata={
                "beat_type": beat_type,
                "supported": supported,
                "framing_kind": "prescriptive_advice" if is_prescriptive else None,
            },
        )
        self._statement_support[stmt_id] = score if supported else 0.0
        self._statement_urls[stmt_id] = corroborating_urls if supported else set()
        return StatementVerification(
            sentence=sentence,
            supported=supported,
            best_score=round(score, 3),
            matched_source_url=best_node.source_url if (supported and best_node) else None,
            supporting_node_ids=supporting_ids,
            corroborating_sources=len(corroborating_urls),
            reason=best_reason,
        )

    def record_statement(self, sentence: str, beat_type: str, supported: bool, source_url: str | None) -> None:
        """Store a verdict reached by the AI fact-checker so metrics and the UI reflect it."""
        stmt_id = f"stmt:{len(self._statement_support)}"
        self.add_node(
            EvidenceNode(
                id=stmt_id,
                node_type=EvidenceNodeType.STATEMENT,
                text=sentence,
                metadata={"beat_type": beat_type, "supported": supported, "checked_by": "ai_fact_checker"},
            )
        )
        self._statement_support[stmt_id] = 1.0 if supported else 0.0
        self._statement_urls[stmt_id] = {source_url} if source_url else set()
        source = next(
            (n for n in self.data.nodes.values() if n.node_type == EvidenceNodeType.SOURCE and n.source_url == source_url),
            None,
        )
        if supported and source_url and source:
            self.add_edge(source.id, stmt_id, EvidenceRelation.SUPPORTS, 1.0, source.text[:200])

    def refresh_metrics(self) -> EvidenceMetrics:
        claims = [n for n in self.data.nodes.values() if n.node_type == EvidenceNodeType.CLAIM]
        limitations = [n for n in self.data.nodes.values() if n.node_type == EvidenceNodeType.LIMITATION]
        corroborated_ids = {
            e.source_id for e in self.data.edges if e.relation == EvidenceRelation.CORROBORATES
        }
        cross_edges = [e for e in self.data.edges if e.relation == EvidenceRelation.CORROBORATES]
        checked = len(self._statement_support)
        supported = sum(1 for v in self._statement_support.values() if v > 0)
        unsupported = checked - supported
        grounded_urls = set().union(*self._statement_urls.values()) if self._statement_urls else set()

        self.data.metrics.claims_extracted = len(claims)
        self.data.metrics.limitations_extracted = len(limitations)
        self.data.metrics.corroborated_claims = len(corroborated_ids)
        self.data.metrics.cross_source_edges = len(cross_edges)
        self.data.metrics.statements_checked = checked
        self.data.metrics.supported_statements = supported
        self.data.metrics.unsupported_statements = unsupported
        self.data.metrics.unsupported_rate = round(unsupported / checked, 4) if checked else 0.0
        self.data.metrics.verification_accuracy = round(supported / checked, 4) if checked else 1.0
        self.data.metrics.evidence_coverage = round(len(grounded_urls) / max(1, len({n.source_url for n in self.data.nodes.values() if n.node_type == EvidenceNodeType.SOURCE})), 4)
        self.data.metrics.mean_support_score = round(
            sum(self._statement_support.values()) / checked, 4
        ) if checked else 0.0
        return self.data.metrics

    def _reindex_statements(self) -> None:
        for node in self.data.nodes.values():
            if node.node_type == EvidenceNodeType.STATEMENT:
                self._statement_support[node.id] = 1.0 if node.metadata.get("supported") else 0.0
                self._statement_urls[node.id] = set()

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        ta, tb = _tokens(a), _tokens(b)
        if not ta or not tb:
            return 0.0
        overlap = len(ta & tb) / len(ta)
        f1 = 2 * len(ta & tb) / (len(ta) + len(tb))
        seq = difflib.SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()
        return round(min(1.0, 0.50 * overlap + 0.30 * f1 + 0.20 * seq), 4)

    def to_json(self) -> dict[str, Any]:
        return self.data.model_dump(mode="json")
