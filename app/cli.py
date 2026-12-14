import argparse
import asyncio
from pathlib import Path

from app.agent.educator_agent import EducatorAgent
from app.agent.performance_intelligence import PerformanceIntelligence
from app.agent.production_agent import ProductionAgent
from app.agent.research_agent import ResearchAgent
from app.agent.topic_discovery import TopicDiscovery, parse_trend_file
from app.config import get_settings
from app.schemas import ContentPillar
from app.services.character_service import CharacterService
from app.services.lesson_pipeline import LessonPipeline
from app.services.orchestrator import ContentOrchestrator
from app.services.pipeline import VideoPipeline


async def main() -> None:
    parser = argparse.ArgumentParser(description="AgentOs: ReAct research and Sensei AI content pipeline.")
    parser.add_argument("topic", nargs="?", help="Topic or research task, e.g. 'Why do we procrastinate on things that matter?'")
    parser.add_argument("--duration", type=int, default=None, help="Target video duration in seconds (20/30/45/60; auto-recommended with --auto)")
    parser.add_argument("--level", default="beginner", help="Audience level (default: beginner)")
    parser.add_argument("--auto", action="store_true", help="Run Discovery -> Research (ReAct) -> Audience -> Script -> Quality -> Production")
    parser.add_argument("--discover", action="store_true", help="Discover and rank multi-pillar topics (with --auto, produce the top topic)")
    parser.add_argument("--pillar", choices=[p.value for p in ContentPillar], default=None, help="Filter or steer discovery by content pillar")
    parser.add_argument("--trend-file", type=str, default=None, help="Optional JSON/CSV file of real trend signals")
    parser.add_argument("--no-feedback", action="store_true", help="Disable performance-feedback weighting")
    parser.add_argument("--import-analytics", type=str, default=None, help="Import a TikTok Studio CSV/JSON performance export")
    parser.add_argument("--performance-report", action="store_true", help="Print audience performance insights and experiment results")
    parser.add_argument("--research-only", action="store_true", help="Run only the ReAct ResearchAgent and print trace + brief")
    parser.add_argument("--eval-iterations", action="store_true", help="Benchmark ReAct budgets (2/4/6/8) on Evidence Graph metrics")
    parser.add_argument("--no-media", action="store_true", help="With --auto: stop after Quality gate (skip image/video)")
    parser.add_argument("--no-illustrations", action="store_true", help="Skip per-scene illustration generation")
    parser.add_argument("--max-iterations", type=int, default=8, help="Max ReAct tool iterations (2-10)")
    parser.add_argument("--setup-character", action="store_true", help="Generate or refresh assets/character/sensei.png")
    parser.add_argument("--lesson", action="store_true", help="Run the EducatorAgent and print the lesson JSON only")
    parser.add_argument("--image", action="store_true", help="Generate the lesson and render a 1080x1920 TikTok PNG")
    parser.add_argument("--storyboard-only", action="store_true", help="Print the video storyboard JSON without rendering")
    parser.add_argument("--with-video", action="store_true", help="Also render the lesson as a narrated 9:16 MP4")
    parser.add_argument("--revisions", type=int, default=2, help="Max lesson self-revision passes (0-4)")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible offline generation")
    args = parser.parse_args()

    settings = get_settings()
    pillar = ContentPillar(args.pillar) if args.pillar else None

    if args.setup_character:
        path = await CharacterService(settings).ensure_character(force=True)
        print(f"Sensei character saved to: {path.resolve()}")
        if not args.topic:
            return

    if args.import_analytics:
        perf = PerformanceIntelligence(settings)
        summary = perf.import_file(Path(args.import_analytics))
        print(f"Imported {summary['imported']} video rows ({summary['linked_to_runs']} linked to runs). Total stored: {summary['total_stored']}")
        if not args.performance_report:
            return

    if args.performance_report:
        perf = PerformanceIntelligence(settings)
        insights = perf.analyze()
        print(f"Performance insights: {insights.total_videos} videos, {insights.total_views} total views, sufficient_data={insights.sufficient_data}")
        for note in insights.notes:
            print(f"  Note: {note}")
        print(f"  Pillar weights: {insights.recommended_pillar_weights}")
        if insights.preferred_hooks:
            print(f"  Preferred hooks: {insights.preferred_hooks}")
        for row in insights.pillar_ranking:
            print(f"  Pillar {row['key']}: videos={row['videos']} views={row['views']} watch_ratio={row['avg_watch_ratio']} shares/1k={row['shares_per_1k']} follows/1k={row['follows_per_1k']} growth={row['shrunk_growth_index']}")
        for exp in perf.load_experiments():
            print(f"  Experiment {exp.experiment_id} [{exp.status}]: {exp.name} -> winner={exp.winner_variant_id} | {exp.conclusion or exp.hypothesis}")
        return

    if not args.topic and not args.discover:
        parser.error("topic is required unless --setup-character, --discover, --import-analytics, or --performance-report is used")

    duration = max(15, min(90, args.duration)) if args.duration else None

    if args.discover and not args.auto:
        trends = parse_trend_file(Path(args.trend_file)) if args.trend_file else None
        feedback = None if args.no_feedback else PerformanceIntelligence(settings).feedback_context()
        candidates = await TopicDiscovery(settings).discover(
            pillar=pillar,
            limit=8,
            include_live=True,
            trend_signals=trends,
            pillar_weights=feedback["pillar_weights"] if feedback else None,
            hook_prior=feedback["hook_prior"] if feedback else None,
            fetch_feeds=True,
        )
        print("Ranked topic opportunities (editorial hypotheses, not virality predictions):")
        for idx, c in enumerate(candidates, start=1):
            a = c.assessment
            print(f"{idx}. [{c.pillar.value}] {c.topic}")
            print(f"   audience={a.audience_score}/10 evidence={a.evidence_score}/10 confidence={a.confidence} trend={a.trend_relevance} gap={a.evidence_gap}")
            print(f"   hook ({a.hook_type.value}): {a.suggested_hook}")
            print(f"   source: {c.source_kind} | {c.evidence_hint[:140]}")
        return

    if args.research_only:
        result = await ResearchAgent(settings).run(args.topic, max_iterations=args.max_iterations)
        print(f"Stop reason: {result.stop_reason} ({result.iterations} tool calls)")
        for step in result.trace:
            if step["action"]:
                print(f"\n[Step {step['step']}] Thought: {step['thought']}")
                print(f"  Action: {step['action']}({step['arguments']})")
                print(f"  Observation [{step['status']}]: {step['observation'][:400]}")
            else:
                print(f"\n[Final] Thought: {step['thought']}")
        print("\nResearch Brief:")
        print(result.brief.model_dump_json(indent=2))
        return

    if args.eval_iterations:
        import json

        orchestrator = ContentOrchestrator(settings)
        rows = await orchestrator.evaluate_iterations(args.topic, target_duration_seconds=duration or 30)
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        import re

        slug = re.sub(r"[^a-z0-9]+", "-", args.topic.lower()).strip("-")[:36] or "task"
        out_file = settings.output_dir / f"iteration_evaluation_{slug}.json"
        out_file.write_text(json.dumps({"task": args.topic, "results": rows}, indent=2), encoding="utf-8")
        print(f"{'Budget':>6} | {'Used':>4} | {'Retr':>4} | {'Verif':>5} | {'Claims':>6} | {'Corr':>4} | {'Unsupp%':>7} | {'Acc':>5} | {'Conf':>5} | Stop")
        print("-" * 92)
        for r in rows:
            print(
                f"{r['iteration_budget']:>6} | {r['iterations_used']:>4} | {r['sources_retrieved']:>4} | "
                f"{r['sources_verified']:>5} | {r['claims_extracted']:>6} | {r['corroborated_claims']:>4} | "
                f"{r['unsupported_rate'] * 100:>6.1f}% | {r['verification_accuracy']:>5.2f} | "
                f"{r['confidence']:>5.2f} | {r['stop_reason']}"
            )
        print(f"\nSaved evaluation to: {out_file.resolve()}")
        return

    if args.auto:
        orchestrator = ContentOrchestrator(settings)
        result = await orchestrator.run(
            task=args.topic,
            target_duration_seconds=duration,
            max_react_iterations=args.max_iterations,
            produce_media=not args.no_media,
            illustrate_scenes=not args.no_illustrations,
            seed=args.seed,
            pillar=pillar,
            use_feedback=not args.no_feedback,
            discover_topic=args.discover,
        )
        print(f"Run directory: {result.run_dir}")
        print(f"ReAct: {result.react_iterations} tool calls, stop={result.react_stop_reason}")
        print(f"Research title: {result.research.title}")
        print(f"Confidence: {result.research.confidence} | Sources: {[s.url for s in result.research.sources]}")
        if result.audience:
            a = result.audience
            print(f"Audience: pillar={a.content_pillar.value} score={a.audience_score}/10 evidence={a.evidence_score}/10 gap={a.evidence_gap} duration={result.script.target_duration_seconds}s")
            print(f"Audience hook ({a.hook_type.value}): {a.suggested_hook}")
            if a.risks:
                print(f"Audience risks: {a.risks}")
        print(f"Quality gate: approved={result.quality.approved} "
              f"(fact={result.quality.fact_check_score}, originality={result.quality.originality_score}, script={result.quality.script_score})")
        if result.quality.issues:
            print(f"Quality notes: {result.quality.issues}")
        if result.production:
            print(f"Poster: {result.production.image_path}")
            print(f"Video: {result.production.video_path}")
            print(f"Illustrated scenes: {len(result.production.scene_images)}")
        print(f"Publish status: {result.publish_status}")
        return

    if args.lesson:
        result = await EducatorAgent(settings).generate_lesson(
            args.topic,
            target_duration_seconds=duration or 30,
            audience_level=args.level,
            max_revisions=args.revisions,
            seed=args.seed,
        )
        print(result.lesson.model_dump_json(indent=2))
        return

    if args.image:
        pipeline = LessonPipeline(settings)
        result = await pipeline.generate(
            topic=args.topic,
            target_duration_seconds=duration or 30,
            audience_level=args.level,
            max_revisions=args.revisions,
            seed=args.seed,
        )
        print(f"Title: {result.lesson.title}")
        print(f"Concept: {result.lesson.concept}")
        for idx, beat in enumerate(result.lesson.beats, start=1):
            print(f"  Beat {idx} [{beat.beat_type.value} | {beat.duration_seconds}s]: {beat.narration}")
        print(f"Poster hook: {result.lesson.poster_hook}")
        print(f"Poster takeaway: {result.lesson.poster_takeaway}")
        print(f"Image provider: {result.image_provider}")
        print(f"Lesson revisions used: {result.revisions_used}")
        print("Quality checks:")
        for check in result.quality_checks:
            status = "PASS" if check.passed else "FAIL"
            print(f"  [{status}] {check.name}: {check.detail}")
        print(f"Image saved to: {result.image_path}")

        if args.with_video:
            work_dir = Path(result.image_path).parent
            prod = await ProductionAgent(settings).produce(
                result.lesson, work_dir, seed=args.seed, illustrate_scenes=not args.no_illustrations
            )
            print(f"Video saved to: {prod.video_path}")
        return

    if args.storyboard_only:
        result = await EducatorAgent(settings).generate_lesson(args.topic, duration or 30, audience_level=args.level)
        print(result.lesson.to_storyboard().model_dump_json(indent=2))
        return

    result = await VideoPipeline(settings).generate(args.topic, duration or 30)
    print(f"Title: {result.storyboard.title}")
    for idx, scene in enumerate(result.storyboard.scenes, start=1):
        print(f"  Scene {idx} [{scene.scene_type.value} | {scene.duration_seconds}s]: {scene.caption}")
    print(f"Voice provider: {result.tts_provider}")
    print(f"Video saved to: {result.video_path}")


if __name__ == "__main__":
    asyncio.run(main())
