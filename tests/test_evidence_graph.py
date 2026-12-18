import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.agent.evidence_graph import EvidenceGraph
from app.agent.quality_agent import QualityAgent
from app.agent.research_agent import ResearchAgent
from app.config import Settings
from app.schemas import (
    EvidenceNodeType,
    EvidenceRelation,
    LessonBeat,
    LessonBeatType,
    LessonPackage,
    ResearchBrief,
    ResearchSource,
    VerifiedClaim,
)

PAPER_A = {
    "arxiv_id": "2612.17347v1",
    "url": "https://arxiv.org/abs/2612.17347v1",
    "pdf_url": "",
    "title": "MI-MMSearch: Multi-Image Benchmark for Multimodal Agentic Search",
    "abstract": (
        "Multimodal search agents still exhibit shallow multimodal reasoning. "
        "We introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image and 3-image settings. "
        "Evaluations reveal significant performance degradation as image cardinality increases."
    ),
    "published": "2026-12-10",
    "authors": ["A. Researcher"],
    "categories": ["cs.AI"],
}

PAPER_B = {
    "arxiv_id": "2612.17000v1",
    "url": "https://arxiv.org/abs/2612.17000v1",
    "pdf_url": "",
    "title": "Multi-Image Agentic Search Benchmark and Evaluation",
    "abstract": (
        "We introduce a multi-image benchmark of 120 tasks for agentic search. "
        "We find that performance degradation increases with more images in agentic search."
    ),
    "published": "2026-12-09",
    "authors": ["B. Researcher"],
    "categories": ["cs.AI"],
}


def _brief() -> ResearchBrief:
    return ResearchBrief(
        topic="Multimodal Agentic Search",
        title="Multi-Image Agent Benchmarks",
        summary=PAPER_A["abstract"],
        sources=[
            ResearchSource(url=PAPER_A["url"], title=PAPER_A["title"], published="2026-12-10", relevance=0.95),
            ResearchSource(url=PAPER_B["url"], title=PAPER_B["title"], published="2026-12-09", relevance=0.85),
        ],
        verified_claims=[
            VerifiedClaim(
                claim="We introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image and 3-image settings.",
                source_url=PAPER_A["url"],
                evidence="We introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image and 3-image settings.",
            ),
            VerifiedClaim(
                claim="We introduce a multi-image benchmark of 120 tasks for agentic search.",
                source_url=PAPER_B["url"],
                evidence="We introduce a multi-image benchmark of 120 tasks for agentic search.",
            ),
        ],
        limitations=["Evaluations reveal significant performance degradation as image cardinality increases."],
        audience_relevance="Relevant to students testing multimodal agents.",
        content_angles=["Multi-image limits"],
        suggested_hook="Can AI agents reason across multiple images?",
        confidence=0.9,
    )


class EvidenceGraphTests(unittest.TestCase):
    def test_graph_nodes_edges_and_corroboration(self) -> None:
        graph = EvidenceGraph.from_research_brief(_brief(), sources_retrieved=4, sources_verified=2)
        types = [n.node_type for n in graph.data.nodes.values()]
        self.assertEqual(types.count(EvidenceNodeType.SOURCE), 2)
        self.assertEqual(types.count(EvidenceNodeType.CLAIM), 2)
        self.assertEqual(types.count(EvidenceNodeType.LIMITATION), 1)
        relations = {e.relation for e in graph.data.edges}
        self.assertIn(EvidenceRelation.REPORTS, relations)
        self.assertIn(EvidenceRelation.CORROBORATES, relations)
        self.assertIn(EvidenceRelation.LIMITS, relations)
        self.assertGreaterEqual(graph.data.metrics.corroborated_claims, 1)
        self.assertEqual(graph.data.metrics.sources_retrieved, 4)

    def test_supported_and_unsupported_statements_rate(self) -> None:
        graph = EvidenceGraph.from_research_brief(_brief())
        ok = graph.verify_statement("We introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image and 3-image settings.")
        bad_number = graph.verify_statement("MI-MMSearch contains 9999 questions across 8 images.")
        fabricated = graph.verify_statement("Quantum teleportation chips cure all human diseases instantly.")
        self.assertTrue(ok.supported)
        self.assertFalse(bad_number.supported)
        self.assertFalse(fabricated.supported)

        metrics = graph.refresh_metrics()
        self.assertEqual(metrics.statements_checked, 3)
        self.assertEqual(metrics.supported_statements, 1)
        self.assertEqual(metrics.unsupported_statements, 2)
        self.assertAlmostEqual(metrics.unsupported_rate, 2 / 3, places=3)
        self.assertAlmostEqual(metrics.verification_accuracy, 1 / 3, places=3)

    def test_polarity_conflict_refuted(self) -> None:
        graph = EvidenceGraph.from_research_brief(_brief())
        verdict = graph.verify_statement(
            "Multimodal agents perfectly solve multi-image reasoning without errors and eliminate performance degradation."
        )
        self.assertFalse(verdict.supported)
        self.assertIn(EvidenceRelation.REFUTES, {e.relation for e in graph.data.edges})

    def test_per_source_number_consistency(self) -> None:
        brief = _brief()
        brief.verified_claims[0].claim = "We introduce benchmark 339 for multimodal search."
        graph = EvidenceGraph.from_research_brief(brief)
        verdict = graph.verify_statement("The second study built benchmark 339 for agentic search.")
        self.assertFalse(verdict.supported)

    def test_iteration_budget_scales_verified_sources(self) -> None:
        async def fake_query(search_query, id_list, max_results):
            if id_list:
                return [PAPER_A] if "17347" in id_list else [PAPER_B]
            return [PAPER_A, PAPER_B]

        async def run() -> None:
            with patch("app.agent.research_agent._query_arxiv", side_effect=fake_query):
                agent = ResearchAgent(Settings(openai_api_key=None))
                small = await agent.run("Find recent AI agent research", max_iterations=4)
                large = await agent.run("Find recent AI agent research", max_iterations=8)

            self.assertEqual(small.evidence_metrics.sources_verified, 1)
            self.assertEqual(small.evidence_metrics.claims_extracted, 1)
            self.assertEqual(small.evidence_metrics.corroborated_claims, 0)

            self.assertEqual(large.evidence_metrics.sources_verified, 2)
            self.assertGreaterEqual(large.evidence_metrics.claims_extracted, 2)
            self.assertGreaterEqual(large.evidence_metrics.corroborated_claims, 1)
            self.assertGreater(large.brief.confidence, small.brief.confidence)

        asyncio.run(run())

    def test_quality_agent_uses_graph_and_blocks_unsupported(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                qa = QualityAgent(Settings(openai_api_key=None, output_dir=Path(tmp)))
                good_beat = LessonBeat(
                    beat_type=LessonBeatType.EXPLANATION,
                    narration="We introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image and 3-image settings.",
                    caption="339-question benchmark",
                    visual_prompt="anime mentor examining a glowing benchmark scroll",
                    duration_seconds=8.0,
                )
                bad_beat = good_beat.model_copy(update={
                    "narration": "Multimodal agents perfectly solve all tasks with 99.9% accuracy.",
                })
                base = dict(
                    topic="t", title="Multi-Image Benchmarks", concept="MI-MMSearch", poster_hook="Can AI reason across images?",
                    poster_takeaway="Test AI agents on your own multi-image tasks before trusting demos.", diagram_steps=["A", "B", "C"],
                    anime_background_prompt="anime dojo, no text, no watermark",
                    hashtags=["#AI", "#Research", "#Tech"],
                )
                hook = LessonBeat(beat_type=LessonBeatType.HOOK, narration="Can AI agents really reason across multiple images?", caption="Multi-image reasoning?", visual_prompt="anime mentor with glowing scroll", diagram_label="AI RESEARCH", duration_seconds=4.0)
                expl = LessonBeat(beat_type=LessonBeatType.EXPLANATION, narration="Researchers introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image and 3-image settings to test multimodal search agents. Another team introduces a multi-image benchmark of 120 tasks for agentic search.", caption="339-question benchmark", visual_prompt="anime mentor unrolling glowing scroll", diagram_label="BENCHMARK", duration_seconds=12.0)
                bad_expl = expl.model_copy(update={"narration": "Multimodal agents perfectly solve all tasks with 99.9% accuracy."})
                example = LessonBeat(beat_type=LessonBeatType.EXAMPLE, narration="Evaluations reveal significant performance degradation as image cardinality increases across multi-image search tasks, exposing failures in cross-image grounding and planning.", caption="Performance drops with more images", visual_prompt="anime scroll dissolving into embers", diagram_label="LIMITATION", duration_seconds=12.0)
                takeaway = LessonBeat(beat_type=LessonBeatType.TAKEAWAY, narration="Test AI agents on your own multi-image tasks before trusting a demo.", caption="Test AI yourself", visual_prompt="anime mentor offering glowing page", diagram_label="KEY TAKEAWAY", duration_seconds=6.0)

                good = LessonPackage(beats=[hook, expl, example, takeaway], **base)
                bad = LessonPackage(beats=[hook, bad_expl, example, takeaway], **base)

                good_report = await qa.evaluate(good, _brief(), 30, check_duplicates=False)
                bad_report = await qa.evaluate(bad, _brief(), 30, check_duplicates=False)

                self.assertIsNotNone(good_report.evidence_metrics)
                self.assertIsNotNone(good_report.evidence_graph)
                self.assertTrue(good_report.draft, msg=good_report.issues)
                self.assertFalse(good_report.approved)  # Word overlap alone must never approve.
                self.assertFalse(bad_report.approved or bad_report.draft)
                self.assertGreater(bad_report.evidence_metrics.unsupported_rate, 0.0)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
