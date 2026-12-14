import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from app.agent.creative import CreativePolicy
from app.agent.creative.asset_graph import AssetGraph
from app.agent.creative.backends import OpenAIVisionBackend
from app.agent.creative.contracts import BenchmarkCategory, EvaluationBenchmarkItem, EvaluatorRunRecord, HumanReview
from app.agent.creative.reliability import EvaluatorReliabilityMonitor
from app.agent.creative.revision_controller import (
    REVISION_REACT_SYSTEM_TEMPLATE,
    RevisionController,
    RevisionSession,
)
from app.agent.performance_intelligence import PerformanceIntelligence
from app.agent.production_agent import ProductionAgent
from app.agent.react.executor import ToolExecutor
from app.agent.react.state import ReActState
from app.agent.research_agent import ResearchAgent
from app.config import Settings
from app.schemas import ExperimentType, ExperimentVariant, LessonPackage
from tests.creative_helpers import make_image
from tests.evaluation_helpers import NOW, make_context, make_report
from tests.test_creative_critic import _lesson
from tests.test_revision_controller import _brief

ARXIV_PAPER = {
    "arxiv_id": "2612.16993v1",
    "url": "https://arxiv.org/abs/2612.16993v1",
    "pdf_url": "",
    "title": "Verified Coding",
    "abstract": (
        "We show that verified coding pipelines improve software reliability across benchmarks. "
        "Our results demonstrate fewer regressions when proofs accompany generated patches. "
        "However, proof generation adds latency to each build."
    ),
    "published": "2026-12-10",
    "authors": ["Researcher"],
    "categories": ["cs.AI"],
}

OPENALEX_WORK = {
    "reference_id": "W123",
    "url": "https://doi.org/10.1037/0033-2909.133.1.65",
    "title": "The nature of procrastination",
    "abstract": (
        "We show that procrastination is strongly associated with task aversiveness and low self-efficacy. "
        "Meta-analysis results show that neuroticism has only a weak connection to procrastination. "
        "However, self-report measures limit some conclusions."
    ),
    "published": "2007-01-01",
    "authors": ["Steel"],
    "venue": "Psychological Bulletin",
    "cited_by_count": 5000,
    "categories": ["Psychology"],
    "is_retracted": False,
}


class RevisionAuditRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(
            openai_api_key=None,
            elevenlabs_api_key=None,
            output_dir=self.root / "out",
            image_provider="procedural",
            video_width=1080,
            video_height=1920,
            video_fps=12,
        )
        self.policy = CreativePolicy(require_narration=False, max_revision_attempts=1)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_static_run(self, name: str = "run") -> Path:
        run_dir = self.root / name
        (run_dir / "frames").mkdir(parents=True)
        imgs = [
            make_image(run_dir / "frames" / f"scene_{i}.png", p, m)
            for i, (p, m) in enumerate(zip(
                [((10, 20, 50), (220, 60, 40)), ((40, 10, 20), (240, 190, 80)), ((10, 50, 40), (180, 220, 240)), ((30, 20, 60), (200, 220, 120))],
                ["circle", "bars", "triangle", "grid"],
            ))
        ]
        lesson = _lesson()
        (run_dir / "lesson.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "research_brief.json").write_text(_brief().model_dump_json(indent=2), encoding="utf-8")
        asyncio.run(
            ProductionAgent(self.settings).produce(
                lesson, run_dir, seed=7, reuse_scene_images={i: p for i, p in enumerate(imgs)},
                motion_profile="static", transition="fade",
            )
        )
        return run_dir

    def test_rerun_preserves_v2_and_writes_lesson_json(self) -> None:
        run_dir = self._make_static_run()
        ctrl = RevisionController(self.settings, self.policy)
        r1 = asyncio.run(ctrl.improve(run_dir, max_attempts=1))
        self.assertEqual(r1["best_version"], 2)
        v2 = run_dir / "versions" / "v2"
        lesson_v2 = LessonPackage.model_validate_json((v2 / "lesson.json").read_text(encoding="utf-8"))
        self.assertEqual(len(lesson_v2.beats), 4)
        sentinel = v2 / "sentinel.txt"
        sentinel.write_text("keep v2", encoding="utf-8")

        r2 = asyncio.run(ctrl.improve(run_dir, max_attempts=1))
        self.assertTrue(sentinel.exists(), "Re-running improve() must never delete an existing version directory")
        self.assertEqual(r2["base_version"], 2, "Second run should resume from best accepted version v2")
        self.assertEqual(r2["best_version"], 2)
        self.assertEqual(r2["stop_reason"], "creative_policy_satisfied")
        self.assertFalse((run_dir / "versions" / "v3").exists())

    def test_react_analyze_rejects_path_traversal(self) -> None:
        run_dir = self._make_static_run()
        ctrl = RevisionController(self.settings, self.policy)
        session = RevisionSession(
            run_dir=run_dir,
            project_run_dir=run_dir,
            base_version=1,
            target_version=2,
            version_dir=run_dir / "versions" / "v2",
            base_lesson=_lesson(),
            lesson=_lesson(),
            plan=ctrl.planner.create_plan(asyncio.run(ctrl.evaluate_existing(run_dir / "final.mp4"))[1], lesson=_lesson()),
            asset_graph=AssetGraph.from_lesson("v", _lesson(), run_dir),
        )
        registry = ctrl._build_registry(session)
        outside = self.root / "outside.mp4"
        outside.write_bytes(b"not a video")
        for bad_path in (str(outside), "/etc/passwd", "../../../etc/passwd"):
            res = asyncio.run(ToolExecutor(registry).execute("analyze_video", {"video_path": bad_path}, ReActState(task="t", agent_name="t")))
            self.assertFalse(res.ok, bad_path)
            self.assertIn("outside allowed run/output directories", res.error)

    def test_revision_react_prompt_has_no_research_routing_rules(self) -> None:
        from app.agent.react.engine import ReActEngine
        from app.agent.react.registry import ToolRegistry

        engine = ReActEngine(ToolRegistry(), self.settings, system_template=REVISION_REACT_SYSTEM_TEMPLATE)
        prompt = engine.context.system_prompt("creative_revision_controller")
        self.assertNotIn("search_arxiv", prompt)
        self.assertNotIn("OpenAlex", prompt)
        research_prompt = ResearchAgent(self.settings).engine.context.system_prompt("ResearchAgent")
        self.assertIn("search_arxiv", research_prompt)


class PersistenceAuditRegressionTests(unittest.TestCase):
    def test_corrupt_experiments_store_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pi = PerformanceIntelligence(Settings(openai_api_key=None, output_dir=Path(tmp)))
            pi.create_experiment(
                "Exp A", ExperimentType.DURATION_VARIATION, "20s beats 30s",
                [ExperimentVariant(variant_id="v1", label="20s"), ExperimentVariant(variant_id="v2", label="30s")],
            )
            pi.experiments_path.write_text("[{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                pi.load_experiments()
            with self.assertRaises(ValueError):
                pi.create_experiment(
                    "Exp B", ExperimentType.DURATION_VARIATION, "30s beats 45s",
                    [ExperimentVariant(variant_id="v1", label="20s"), ExperimentVariant(variant_id="v2", label="30s")],
                )
            self.assertEqual(pi.experiments_path.read_text(encoding="utf-8"), "[{corrupt")

    def test_corrupt_videos_jsonl_refuses_overwrite_and_atomic_save_leaves_no_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pi = PerformanceIntelligence(Settings(openai_api_key=None, output_dir=Path(tmp)))
            csv_path = Path(tmp) / "export.csv"
            csv_path.write_text("Video ID,Total views,Video duration\nv1,1000,00:30\n", encoding="utf-8")
            pi.import_file(csv_path)
            self.assertEqual(len(pi.load_videos()), 1)
            self.assertEqual([p for p in pi.store_dir.iterdir() if p.suffix == ".tmp"], [])
            with pi.videos_path.open("a", encoding="utf-8") as fh:
                fh.write("{broken json line\n")
            with self.assertRaises(ValueError):
                pi.load_videos()
            with self.assertRaises(ValueError):
                pi.import_file(csv_path)
            self.assertIn("{broken json line", pi.videos_path.read_text(encoding="utf-8"))


class ResearchFallbackRegressionTests(unittest.TestCase):
    def test_arxiv_fetch_failure_falls_back_to_search_abstract(self) -> None:
        async def fake_query(search_query, id_list, max_results):
            if id_list:
                raise RuntimeError("arXiv id_list endpoint timeout")
            return [ARXIV_PAPER]

        with tempfile.TemporaryDirectory() as tmp, patch("app.agent.research_agent._query_arxiv", side_effect=fake_query):
            res = asyncio.run(ResearchAgent(Settings(openai_api_key=None, output_dir=Path(tmp))).run("Find recent AI coding research", max_iterations=6))
        self.assertEqual(res.brief.sources[0].url, ARXIV_PAPER["url"])
        self.assertGreater(len(res.brief.verified_claims), 0)
        self.assertIsNotNone(res.brief.evidence_graph)
        assert res.brief.evidence_graph is not None
        self.assertIn("src:0", res.brief.evidence_graph.nodes)
        assert res.brief.evidence_metrics is not None
        self.assertEqual(res.brief.evidence_metrics.sources_verified, 1)
        self.assertTrue(res.stop_reason.startswith("repeated_action_loop_detected"))

    def test_openalex_fetch_failure_falls_back_to_search_abstract(self) -> None:
        async def fake_openalex(query, work_id, max_results, doi=None):
            if work_id or doi:
                raise RuntimeError("OpenAlex work lookup timeout")
            return [OPENALEX_WORK]

        with tempfile.TemporaryDirectory() as tmp, patch("app.agent.reference_sources.query_openalex", side_effect=fake_openalex):
            res = asyncio.run(
                ResearchAgent(Settings(openai_api_key=None, output_dir=Path(tmp))).run(
                    "Why do we procrastinate on things that matter?", max_iterations=6
                )
            )
        self.assertEqual(res.brief.sources[0].url, OPENALEX_WORK["url"])
        self.assertGreater(len(res.brief.verified_claims), 0)
        self.assertIsNotNone(res.brief.evidence_graph)
        assert res.brief.evidence_graph is not None
        self.assertIn("src:0", res.brief.evidence_graph.nodes)


class VisionBackendAuditRegressionTests(unittest.TestCase):
    def test_vlm_hallucinated_timestamps_dropped_and_scores_clamped(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                f0 = make_image(root / "f0.png", ((10, 20, 40), (200, 100, 50)), "circle")
                f1 = make_image(root / "f1.png", ((10, 40, 30), (100, 200, 150)), "bars")
                backend = OpenAIVisionBackend(Settings(openai_api_key="test-key", creative_vision_model="vision-model"))
                payload = {
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "frames": [
                                    {"timestamp": 1.02, "scene_index": 99, "description": "Mentor holds scroll", "scene_relevance_score": 15.0},
                                    {"timestamp": 999.0, "scene_index": 0, "description": "Hallucinated future frame", "scene_relevance_score": 8.0},
                                    {"timestamp": 3.0, "scene_index": 1, "description": "Bars chart", "scene_relevance_score": "high"},
                                ]
                            })
                        }
                    }]
                }
                mock_resp = httpx.Response(200, json=payload, request=httpx.Request("POST", "https://example.test/v1/chat/completions"))
                with patch.object(backend, "is_available", new=AsyncMock(return_value=True)), patch(
                    "httpx.AsyncClient.post", new=AsyncMock(return_value=mock_resp)
                ):
                    out = await backend.describe_frames([(1.0, 0, f0), (3.0, 1, f1)], "test context")
                self.assertEqual(len(out), 2)
                self.assertEqual(out[0].timestamp, 1.0)
                self.assertEqual(out[0].scene_index, 0)
                self.assertEqual(out[0].scene_relevance_score, 10.0)
                self.assertEqual(out[1].timestamp, 3.0)
                self.assertIsNone(out[1].scene_relevance_score)

        asyncio.run(run())


class ReliabilityAuditRegressionTests(unittest.TestCase):
    def _run(self, run_id: str, model: str, codes: list[str]) -> EvaluatorRunRecord:
        return EvaluatorRunRecord(
            run_id=run_id,
            evaluator_id="primary",
            model_name=model,
            rubric_version="3.1.0",
            item_id="bench_01",
            report_id=f"eval_{run_id}",
            scores={},
            critical_codes=codes,
            latency_ms=10.0,
            cost_usd=0.0,
        )

    def test_ai_expected_codes_are_not_treated_as_human_ground_truth(self) -> None:
        review = HumanReview(
            review_id="rev_01",
            video_id="vid_test",
            version=1,
            report_id="eval_run_02",
            reviewer_id="human",
            review_status="completed",
            creative_quality_rating=7.0,
            approved=True,
            created_at=NOW,
        )
        item = EvaluationBenchmarkItem(
            item_id="bench_01",
            title="AI-labeled item with human review lacking critical labels",
            source_kind="synthetic_controlled",
            categories=[BenchmarkCategory.STRONG],
            context=make_context(),
            expected_critical_codes=["black_opening"],
            human_review=review,
        )
        result = EvaluatorReliabilityMonitor().evaluate(
            [self._run("run_01", "model-a", ["black_opening"]), self._run("run_02", "model-b", ["black_opening"])],
            {},
            [item],
        )
        self.assertIsNone(result.critical_failure_recall, "Recall must not be computed against AI-authored expected codes")
        self.assertIsNone(result.repeated_run_consistency, "Different models must not be grouped as repeated runs of one evaluator")


if __name__ == "__main__":
    unittest.main()
