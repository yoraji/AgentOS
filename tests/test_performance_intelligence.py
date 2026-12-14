import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.agent.performance_intelligence import PerformanceIntelligence, parse_performance_file, video_growth_index
from app.config import Settings
from app.schemas import ContentPillar, ExperimentType, ExperimentVariant, HookType, VideoPerformance


def _write_tiktok_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "Video ID", "Video title", "Publish time", "Video duration", "Total views",
        "Average watch time", "Watched full video", "Total likes", "Total shares",
        "Total favorites", "Total comments", "Profile visits", "New followers",
        "Traffic source",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class PerformanceIntelligenceTests(unittest.TestCase):
    def test_csv_import_normalizes_metrics_and_parses_durations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "tiktok.csv"
            _write_tiktok_csv(
                csv_path,
                [
                    {
                        "Video ID": "v1",
                        "Video title": "Why does your brain avoid hard tasks?",
                        "Publish time": "2026-12-01 10:00",
                        "Video duration": "00:30",
                        "Total views": "10,000",
                        "Average watch time": "00:18",
                        "Watched full video": "54%",
                        "Total likes": "800",
                        "Total shares": "250",
                        "Total favorites": "300",
                        "Total comments": "90",
                        "Profile visits": "400",
                        "New followers": "120",
                        "Traffic source": "For You: 0.82, Search: 0.12",
                    }
                ],
            )
            rows = parse_performance_file(csv_path)
            self.assertEqual(len(rows), 1)
            v = rows[0]
            self.assertEqual(v.views, 10000)
            self.assertEqual(v.duration_seconds, 30.0)
            self.assertEqual(v.average_watch_time_seconds, 18.0)
            self.assertEqual(v.completion_rate, 0.54)
            self.assertEqual(v.shares_per_1k, 25.0)
            self.assertEqual(v.saves_per_1k, 30.0)
            self.assertEqual(v.follows_per_1k, 12.0)
            self.assertEqual(v.watch_ratio, 0.6)
            self.assertEqual(v.traffic_source["For You"], 0.82)

    def test_missing_metrics_stay_none_and_renormalize(self) -> None:
        v = VideoPerformance(
            video_id="v_min",
            views=1000,
            shares=10,
            saves=20,
            duration_seconds=30.0,
            content_pillar=ContentPillar.SCIENCE_DISCOVERIES,
        )
        self.assertIsNone(v.average_watch_time_seconds)
        self.assertIsNone(v.watch_ratio)
        self.assertIsNone(v.completion_rate)
        self.assertIsNone(v.new_followers)
        self.assertIsNone(v.profile_visits)
        full = v.model_copy(update={"average_watch_time_seconds": 24.0, "completion_rate": 0.5, "new_followers": 10})
        self.assertGreater(video_growth_index(full), video_growth_index(v))

    def test_links_to_run_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_dir = out / "20261212-100000-pipeline-habits"
            run_dir.mkdir(parents=True)
            (run_dir / "orchestrator_result.json").write_text(
                json.dumps(
                    {
                        "script": {
                            "title": "Habit Formation: What the Research Actually Shows",
                            "topic": "How long does it really take to build a habit?",
                            "poster_hook": "Why willpower fails where tiny habits win",
                            "target_duration_seconds": 45,
                            "content_pillar": "psychology_discipline",
                            "hook_type": "personal_stakes",
                        },
                        "audience": {},
                    }
                ),
                encoding="utf-8",
            )
            csv_path = out / "export.csv"
            _write_tiktok_csv(
                csv_path,
                [
                    {
                        "Video ID": "v_link",
                        "Video title": "Why willpower fails where tiny habits win",
                        "Video duration": "00:45",
                        "Total views": "2000",
                        "Average watch time": "00:25",
                        "Watched full video": "48%",
                        "Total shares": "40",
                        "Total favorites": "60",
                        "Total comments": "10",
                        "New followers": "25",
                    }
                ],
            )
            perf = PerformanceIntelligence(Settings(openai_api_key=None, output_dir=out))
            summary = perf.import_file(csv_path)
            self.assertEqual(summary["linked_to_runs"], 1)
            stored = perf.load_videos()[0]
            self.assertEqual(stored.run_id, run_dir.name)
            self.assertEqual(stored.content_pillar, ContentPillar.PSYCHOLOGY_DISCIPLINE)
            self.assertEqual(stored.hook_type, HookType.PERSONAL_STAKES)
            self.assertEqual(stored.duration_seconds, 45.0)

    def test_minimum_sample_guard_and_shrunk_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            perf = PerformanceIntelligence(Settings(openai_api_key=None, output_dir=Path(tmp)), store_dir=Path(tmp) / "perf")
            small = [
                VideoPerformance(video_id="s1", views=5000, duration_seconds=30.0, content_pillar=ContentPillar.SCIENCE_DISCOVERIES, shares=300, saves=300, average_watch_time_seconds=28.0),
            ]
            perf._save_videos(small)
            guarded = perf.analyze(min_sample_size=5)
            self.assertFalse(guarded.sufficient_data)
            self.assertEqual(guarded.recommended_pillar_weights["psychology_discipline"], 0.40)
            self.assertEqual(guarded.recommended_pillar_weights["science_discoveries"], 0.25)

            large = [
                VideoPerformance(video_id="p1", views=1000, duration_seconds=30.0, content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE, shares=5, saves=5, average_watch_time_seconds=8.0),
                VideoPerformance(video_id="p2", views=1000, duration_seconds=30.0, content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE, shares=5, saves=5, average_watch_time_seconds=9.0),
                VideoPerformance(video_id="p3", views=1000, duration_seconds=30.0, content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE, shares=5, saves=5, average_watch_time_seconds=8.0),
                VideoPerformance(video_id="a1", views=1000, duration_seconds=30.0, content_pillar=ContentPillar.AI_TECHNOLOGY_FUTURE, shares=50, saves=60, average_watch_time_seconds=24.0, new_followers=30),
                VideoPerformance(video_id="a2", views=1000, duration_seconds=30.0, content_pillar=ContentPillar.AI_TECHNOLOGY_FUTURE, shares=55, saves=65, average_watch_time_seconds=25.0, new_followers=32),
                VideoPerformance(video_id="a3", views=1000, duration_seconds=30.0, content_pillar=ContentPillar.AI_TECHNOLOGY_FUTURE, shares=50, saves=60, average_watch_time_seconds=24.0, new_followers=30),
            ]
            perf._save_videos(large)
            insights = perf.analyze(min_sample_size=5)
            self.assertTrue(insights.sufficient_data)
            self.assertLess(insights.recommended_pillar_weights["psychology_discipline"], 0.40)
            self.assertGreater(insights.recommended_pillar_weights["ai_technology_future"], 0.35)
            self.assertGreaterEqual(insights.recommended_pillar_weights["psychology_discipline"], 0.29)
            ctx = perf.feedback_context()
            self.assertIn("pillar_weights", ctx)

    def test_controlled_hook_experiment_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            perf = PerformanceIntelligence(Settings(openai_api_key=None, output_dir=Path(tmp)), store_dir=Path(tmp) / "perf")
            exp = perf.create_experiment(
                name="Procrastination hook test",
                experiment_type=ExperimentType.HOOK_VARIATION,
                hypothesis="Personal stakes hooks outperform myth-busters on psychology topics.",
                topic="Why do we procrastinate on things that matter?",
                min_views_per_variant=1000,
                variants=[
                    ExperimentVariant(variant_id="A", label="Personal stakes", hook_type=HookType.PERSONAL_STAKES),
                    ExperimentVariant(variant_id="B", label="Myth buster", hook_type=HookType.MYTH_BUSTER),
                ],
            )
            pending = perf.evaluate_experiment(exp.experiment_id)
            self.assertEqual(pending.status, "inconclusive")
            self.assertIsNone(pending.winner_variant_id)

            perf._save_videos(
                [
                    VideoPerformance(video_id="va1", views=800, duration_seconds=30.0, content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE, hook_type=HookType.PERSONAL_STAKES, shares=60, saves=50, average_watch_time_seconds=24.0, new_followers=30, experiment_id=exp.experiment_id, variant_id="A"),
                    VideoPerformance(video_id="va2", views=500, duration_seconds=30.0, content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE, hook_type=HookType.PERSONAL_STAKES, shares=35, saves=30, average_watch_time_seconds=23.0, new_followers=18, experiment_id=exp.experiment_id, variant_id="A"),
                    VideoPerformance(video_id="vb1", views=1100, duration_seconds=30.0, content_pillar=ContentPillar.PSYCHOLOGY_DISCIPLINE, hook_type=HookType.MYTH_BUSTER, shares=10, saves=10, average_watch_time_seconds=11.0, new_followers=3, experiment_id=exp.experiment_id, variant_id="B"),
                ]
            )
            perf.attach_video(exp.experiment_id, "A", "va1")
            perf.attach_video(exp.experiment_id, "A", "va2")
            perf.attach_video(exp.experiment_id, "B", "vb1")
            done = perf.evaluate_experiment(exp.experiment_id)
            self.assertEqual(done.status, "completed")
            self.assertEqual(done.winner_variant_id, "A")
            self.assertIn("Personal stakes", done.conclusion)


if __name__ == "__main__":
    unittest.main()
