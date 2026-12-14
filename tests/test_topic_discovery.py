import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.agent.audience_intelligence import AudienceIntelligence
from app.agent.critic import LessonCriticAgent
from app.agent.quality_agent import QualityAgent
from app.agent.research_agent import ResearchAgent
from app.agent.script_agent import ScriptAgent
from app.agent.topic_discovery import TopicDiscovery, parse_trend_file
from app.config import Settings
from app.schemas import ContentPillar, LessonBeat, LessonBeatType, LessonPackage
from tests.test_evidence_graph import PAPER_A, PAPER_B

OPENALEX_WORK = {
    "id": "https://openalex.org/W123456",
    "doi": "https://doi.org/10.1037/0033-2909.133.1.65",
    "title": "The nature of procrastination: A meta-analytic review",
    "publication_date": "2007-01-01",
    "cited_by_count": 5816,
    "is_retracted": False,
    "authorships": [{"author": {"display_name": "P. Steel"}}],
    "primary_location": {"source": {"display_name": "Psychological Bulletin"}},
    "topics": [{"display_name": "Procrastination"}],
    "abstract_inverted_index": {
        "Procrastination": [0],
        "is": [1],
        "a": [2, 17],
        "prevalent": [3],
        "form": [4],
        "of": [5],
        "self-regulatory": [6],
        "failure": [7],
        "that": [8],
        "delays": [9],
        "intended": [10],
        "tasks": [11],
        "despite": [12],
        "expecting": [13],
        "worse": [14],
        "outcomes": [15],
        "overall": [16],
        "meta-analysis": [18],
        "of": [19],
        "691": [20],
        "correlations": [21],
        "reveals": [22],
        "that": [23],
        "task": [24],
        "aversiveness": [25],
        "strongly": [26],
        "predicts": [27],
        "delay": [28],
        "however": [29],
        "self-report": [30],
        "measures": [31],
        "limit": [32],
        "causal": [33],
        "conclusions": [34],
        "in": [35],
        "student": [36],
        "samples": [37],
        "today": [38],
    },
}


class TopicDiscoveryAndRetentionTests(unittest.TestCase):
    def test_evergreen_discovery_spans_pillars_without_fake_trends(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                disc = TopicDiscovery(Settings(openai_api_key=None, output_dir=Path(tmp)))
                with patch.object(disc, "_live_openalex", return_value=[]), patch.object(disc, "_live_arxiv", return_value=[]):
                    candidates = await disc.discover(limit=10, include_live=True)
                pillars = {c.pillar for c in candidates}
                self.assertEqual(pillars, set(ContentPillar))
                for c in candidates:
                    self.assertIsNotNone(c.assessment)
                    self.assertIsNone(c.assessment.trend_relevance)
                    self.assertTrue(c.requires_research)

        asyncio.run(run())

    def test_trend_file_import_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "trends.json"
            jpath.write_text(json.dumps([{"keyword": "habit stacking", "source": "manual", "value": 80}]), encoding="utf-8")
            signals = parse_trend_file(jpath)
            self.assertEqual(len(signals), 1)
            self.assertEqual(signals[0].keyword, "habit stacking")

            cpath = Path(tmp) / "trends.csv"
            cpath.write_text("keyword,source,metric,value\nspaced repetition,manual_search,growth_pct,45\n", encoding="utf-8")
            csv_signals = parse_trend_file(cpath)
            self.assertEqual(csv_signals[0].metric, "growth_pct")
            self.assertEqual(csv_signals[0].value, 45.0)

    def test_research_agent_routes_general_vs_arxiv_topics(self) -> None:
        async def fake_openalex(query, work_id, max_results, doi=None):
            if work_id or doi:
                return [dict(OPENALEX_WORK, reference_id="W123456", url=OPENALEX_WORK["doi"], abstract=" ".join(
                    w for _, w in sorted((p, w) for w, ps in OPENALEX_WORK["abstract_inverted_index"].items() for p in ps)
                ), published="2007-01-01", authors=["P. Steel"], venue="Psychological Bulletin", categories=["Psychology"])]
            return []

        async def fake_arxiv(search_query, id_list, max_results):
            if id_list:
                return [PAPER_A] if "17347" in id_list else [PAPER_B]
            return [PAPER_A, PAPER_B]

        async def run() -> None:
            agent = ResearchAgent(Settings(openai_api_key=None))
            with patch("app.agent.research_agent.query_openalex", side_effect=fake_openalex):
                gen = await agent.run("Why do we procrastinate on things that matter?", max_iterations=8)
            actions = [s["action"] for s in gen.trace if s["action"]]
            self.assertIn("search_references", actions)
            self.assertNotIn("search_arxiv", actions)
            self.assertTrue(all("doi.org" in s.url for s in gen.brief.sources))
            self.assertNotIn("AI Research", gen.brief.title)

            with patch("app.agent.research_agent._query_arxiv", side_effect=fake_arxiv):
                ai = await agent.run("Find recent AI agent research", max_iterations=4)
            ai_actions = [s["action"] for s in ai.trace if s["action"]]
            self.assertIn("search_arxiv", ai_actions)
            self.assertNotIn("search_references", ai_actions)

        asyncio.run(run())

    def test_retention_scripts_all_durations_pass_quality(self) -> None:
        async def fake_openalex(query, work_id, max_results, doi=None):
            abstract = " ".join(
                w for _, w in sorted((p, w) for w, ps in OPENALEX_WORK["abstract_inverted_index"].items() for p in ps)
            )
            return [dict(OPENALEX_WORK, reference_id="W123456", url=OPENALEX_WORK["doi"], abstract=abstract, published="2007-01-01", authors=["P. Steel"], venue="Psychological Bulletin", categories=["Psychology"])]

        async def run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                settings = Settings(openai_api_key=None, output_dir=Path(tmp))
                with patch("app.agent.research_agent.query_openalex", side_effect=fake_openalex):
                    brief = (await ResearchAgent(settings).run("Why do we procrastinate on things that matter?", max_iterations=8)).brief
                aud = await AudienceIntelligence(settings).assess(brief.topic, brief=brief)
                writer = ScriptAgent(settings)
                qa = QualityAgent(settings)
                critic = LessonCriticAgent(settings)

                for dur in (20, 30, 45, 60):
                    script = await writer.write(brief, dur, audience=aud)
                    self.assertEqual(script.content_pillar, ContentPillar.PSYCHOLOGY_DISCIPLINE)
                    self.assertEqual(script.beats[0].beat_type, LessonBeatType.HOOK)
                    self.assertEqual(script.beats[-1].beat_type, LessonBeatType.TAKEAWAY)
                    self.assertLessEqual(len(script.beats[0].narration.split()), 13)
                    self.assertTrue(script.beats[-1].narration.endswith("."))
                    if dur >= 45:
                        self.assertIsNotNone(script.pattern_change_beat)
                        self.assertGreaterEqual(len(script.beats), 5)
                    words = len(script.full_narration.split())
                    self.assertGreaterEqual(words, dur * 2.25 * 0.78)
                    self.assertLessEqual(words, dur * 2.25 * 1.22)
                    for beat in script.beats:
                        self.assertLessEqual(len(beat.visual_prompt), 500)
                    report = await qa.evaluate(script, brief, dur, check_duplicates=False)
                    self.assertTrue(report.approved, msg=f"{dur}s failed: {report.issues}")
                    self.assertEqual(report.fact_check_score, 10.0)
                    critique = await critic.review(script, dur)
                    self.assertTrue(critique.approved)

        asyncio.run(run())

    def test_critic_rejects_generic_motivational_cliches(self) -> None:
        lesson = LessonPackage(
            topic="Discipline",
            title="Discipline Explained",
            concept="Discipline",
            beats=[
                LessonBeat(beat_type=LessonBeatType.HOOK, narration="Why do habits fail?", caption="Why habits fail", visual_prompt="anime mentor in a dark dojo with a scroll", duration_seconds=4.0),
                LessonBeat(beat_type=LessonBeatType.EXPLANATION, narration="Believe in yourself and never give up, because you got this!", caption="Believe in yourself", visual_prompt="anime mentor holding a glowing scroll", duration_seconds=8.0),
                LessonBeat(beat_type=LessonBeatType.EXAMPLE, narration="Did you know that smashing that follow button changes your life?", caption="Did you know?", visual_prompt="anime mentor pointing at a chart", duration_seconds=8.0),
                LessonBeat(beat_type=LessonBeatType.TAKEAWAY, narration="Unlock your potential today and follow for more.", caption="Unlock potential", visual_prompt="anime mentor offering a page", duration_seconds=6.0),
            ],
            poster_hook="Why do habits fail?",
            poster_takeaway="Believe in yourself and never give up today.",
            diagram_steps=["ONE", "TWO", "THREE"],
            anime_background_prompt="anime dojo, no text, no watermark",
            hashtags=["#Mindset", "#Discipline", "#Growth"],
        )
        critique = asyncio.run(LessonCriticAgent(Settings(openai_api_key=None)).review(lesson, 30))
        self.assertFalse(critique.approved)
        self.assertTrue(any("cliché" in i or "bait" in i for i in critique.issues))


if __name__ == "__main__":
    unittest.main()
