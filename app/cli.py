import argparse
import asyncio
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from app.agent.creative import EvaluationDecisionState, EvaluationEngine, EvaluationReport
from app.agent.educator_agent import EducatorAgent
from app.agent.performance_intelligence import PerformanceIntelligence
from app.agent.production_agent import ProductionAgent
from app.agent.research_agent import ResearchAgent
from app.agent.content_scout import ContentScout
from app.agent.topic_discovery import TopicDiscovery, parse_trend_file
from app.config import Settings, get_settings
from app.schemas import ContentPillar, OrchestrateResponse
from app.services.character_service import CharacterService
from app.services.lesson_pipeline import LessonPipeline
from app.services.orchestrator import ContentOrchestrator
from app.services.pipeline import VideoPipeline

if TYPE_CHECKING:
    from app.services.motion.spec import ReelSpec


EVALUATION_EXIT_CODES = {
    EvaluationDecisionState.EVALUATION_PASSED: 0,
    EvaluationDecisionState.IMPROVEMENT_REQUIRED: 1,
    EvaluationDecisionState.NEEDS_MORE_EVIDENCE: 2,
    EvaluationDecisionState.PENDING_HUMAN_APPROVAL: 2,
    EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE: 3,
    EvaluationDecisionState.EVALUATION_FAILED: 4,
    EvaluationDecisionState.PENDING_EVALUATION: 2,
}


async def _run_evaluate_video(settings: Settings, args: argparse.Namespace) -> int:
    engine = EvaluationEngine(settings)
    try:
        with tempfile.TemporaryDirectory(prefix="agentos_eval_") as tmp:
            report, decision = await engine.evaluate_video(
                args.evaluate_video,
                profile_id=args.evaluation_profile,
                require_narration=args.require_narration,
                work_dir=Path(tmp),
            )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 4

    if args.report_out:
        out_path = Path(args.report_out).expanduser().resolve()
        if out_path.exists() and out_path.is_dir():
            print(f"ERROR: --report-out points to a directory: {out_path}", file=sys.stderr)
            return 4
    else:
        out_path = (settings.output_dir / "evaluations" / f"{report.report_id}.json").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(report.model_dump_json(indent=2) + "\n")
        os.replace(tmp_name, out_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    print(f"Evaluation report: {report.report_id} (schema {report.schema_version}, rubric {report.rubric_version}, profile {report.profile_id})")
    print(f"Video: {report.video_id} | {report.duration_seconds:.2f}s | observations={len(report.observations)}")
    ts = report.track_scores
    print(
        f"Track scores: creative={ts.creative_quality} | factual={ts.factual_integrity} | "
        f"technical={ts.technical_correctness} | audience_hypothesis={ts.predicted_audience_potential} "
        f"(not a virality prediction) | observed_audience={ts.observed_audience_performance}"
    )
    print("Dimensions:")
    for f in report.findings:
        score_str = f"{f.score:.2f}" if f.score is not None else "N/A"
        print(f"  {f.dimension.value:24s} [{f.state.value:22s}] score={score_str:>5s} conf={f.confidence:.2f} evidence={len(f.observation_ids)}")
        if f.abstention_reason:
            print(f"      reason: {f.abstention_reason}")
        for w in f.weaknesses[:3]:
            loc = f"{w.start_seconds:.2f}s-{w.end_seconds:.2f}s" if w.start_seconds is not None and w.end_seconds is not None else "global"
            print(f"      - [{w.severity.value}] ({loc}) {w.description}")
    if report.critical_failures:
        print("Critical failures:")
        for cf in report.critical_failures:
            print(f"  - {cf.code} ({cf.category.value}, verified_by={cf.verified_by.value}, blocks={cf.blocks_automatically}): {cf.description}")
    if report.capabilities_unavailable:
        print(f"Unavailable capabilities: {report.capabilities_unavailable}")
    if report.missing_evidence:
        print(f"Missing evidence kinds: {[k.value for k in report.missing_evidence]}")
    print(f"Gate decision: {decision.decision_state.value} | publish_status={decision.publish_status} | requires_human_review={decision.requires_human_review}")
    for reason in decision.reasons:
        print(f"  * {reason}")
    print(f"Saved JSON report: {out_path}")
    return EVALUATION_EXIT_CODES[decision.decision_state]


def _run_reel(settings: Settings, spec_path: str) -> int:
    from app.services.motion.reel import load_spec

    try:
        spec = load_spec(Path(spec_path).expanduser() if spec_path else None)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    slug = re.sub(r"[^a-z0-9]+", "-", spec.title.lower()).strip("-")[:40]
    return _render_reel_spec(spec, (settings.output_dir / f"{datetime.now():%Y%m%d-%H%M%S}-reel-{slug}").resolve())


def _run_pipeline_reel(settings: Settings, result: OrchestrateResponse) -> int:
    """Animate the script the agents just wrote; never animates one the Quality gate rejected."""
    from app.services.motion.from_script import reel_from_script

    if not (result.quality.approved or result.quality.draft):
        print("Reel skipped: the script was blocked by the quality gate.", file=sys.stderr)
        return 1
    if result.quality.draft:
        print("WARNING: DRAFT reel. No AI fact-check ran, so read the script before publishing.", file=sys.stderr)
    try:
        spec = reel_from_script(
            result.script,
            result.production.scene_images if result.production else [],
            [source.url for source in result.research.sources],
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return _render_reel_spec(spec, Path(result.run_dir) / "reel")


def _render_reel_spec(spec: "ReelSpec", out_dir: Path) -> int:
    from app.services.motion.reel import render_reel

    try:
        print(f"Rendering reel: {spec.title}")
        result = render_reel(spec, out_dir)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if result.voice_provider == "silent":
        print("WARNING: no Windows voice available; the reel has captions and music but no narration.", file=sys.stderr)
    print(f"Reel: {result.video_path} ({result.duration:.1f}s, voice={result.voice_provider})")
    print(f"Cover: {result.cover_path}")
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser(description="AgentOs: ReAct research and Sensei AI content pipeline.")
    parser.add_argument("topic", nargs="?", help="Topic or research task, e.g. 'Why do we procrastinate on things that matter?'")
    parser.add_argument("--evaluate-video", type=str, default=None, metavar="PATH", help="Evaluate a local MP4 video offline and write a 12-dimension EvaluationReport JSON")
    parser.add_argument("--report-out", type=str, default=None, help="Optional output JSON path for --evaluate-video (default: output/evaluations/<report_id>.json)")
    parser.add_argument("--evaluation-profile", type=str, default=None, help="Override rubric profile (psychology_discipline, ai_technology_future, science_discoveries, general_story)")
    parser.add_argument("--require-narration", action="store_true", help="With --evaluate-video: treat missing spoken narration as a blocking technical failure")
    parser.add_argument("--duration", type=int, default=None, help="Target video duration in seconds (20/30/45/60; auto-recommended with --auto)")
    parser.add_argument("--level", default="beginner", help="Audience level (default: beginner)")
    parser.add_argument("--auto", action="store_true", help="Run Discovery -> Research (ReAct) -> Audience -> Script -> Quality -> Production")
    parser.add_argument("--discover", action="store_true", help="Discover and rank multi-pillar topics (with --auto, produce the top topic)")
    parser.add_argument("--scout", action="store_true", help="ContentScout: find the best next AI/tech reels and propose angles to choose from (uses the text model)")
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
    parser.add_argument(
        "--reel", nargs="?", const="", default=None, metavar="SPEC.json",
        help="Render an animated motion-graphics reel from a ReelSpec JSON (default: the built-in octopus reel). With --auto: also animate the approved script",
    )
    parser.add_argument("--control-center", action="store_true", help="Start the AgentOS Control Center API + web UI and open it in the default browser")
    parser.add_argument("--host", type=str, default=None, help="Control Center bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Control Center bind port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser when starting --control-center")
    args = parser.parse_args()
    if args.auto and args.reel:  # `--auto --reel "My topic"`: argparse hands the topic to --reel.
        if args.topic:
            parser.error("--reel takes no SPEC.json with --auto; the agents write the script")
        args.topic, args.reel = args.reel, ""

    settings = get_settings()
    pillar = ContentPillar(args.pillar) if args.pillar else None

    if args.control_center:
        from app.control_center.launcher import run_control_center

        return await run_control_center(
            settings,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )

    if args.reel is not None and not args.auto:
        return _run_reel(settings, args.reel)

    if args.evaluate_video:
        return await _run_evaluate_video(settings, args)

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

    if args.scout:
        result = await ContentScout(settings).scout()
        print(f"ContentScout ({result.decision_mode}, {result.iterations} tool calls, {result.candidates_seen} candidates seen)")
        print("Proposed reels, for you to choose from (editorial picks, not virality predictions):")
        for idx, pick in enumerate(result.picks, start=1):
            print(f"{idx}. {pick.angle}")
            print(f"   hook: {pick.hook}")
            if pick.reason:
                print(f"   why: {pick.reason}")
            signal = pick.trend_signal
            facts = [f"evidence: {pick.evidence_depth} cited works" if pick.evidence_depth is not None else "evidence: unknown"]
            if signal:
                facts.append(f"{signal.source} {signal.metric}={signal.value:g}")
            print(f"   {' | '.join(facts)} | based on: {pick.based_on[:100]}")
            for url in pick.source_urls[:2]:
                print(f"   source: {url}")
            print(f'   make it: python -m app.cli "{pick.angle}" --auto')
        for note in result.notes:
            print(f"Note: {note}")
        return

    if not args.topic and not args.discover:
        parser.error("topic is required unless --control-center, --setup-character, --discover, --scout, --import-analytics, --performance-report, or --evaluate-video is used")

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
        print(f"Quality gate: approved={result.quality.approved} draft={result.quality.draft} "
              f"(fact={result.quality.fact_check_score}, originality={result.quality.originality_score}, script={result.quality.script_score})")
        if result.quality.issues:
            print(f"Quality notes: {result.quality.issues}")
        if result.production:
            print(f"Poster: {result.production.image_path}")
            print(f"Video: {result.production.video_path}")
            print(f"Illustrated scenes: {len(result.production.scene_images)}")
        print(f"Publish status: {result.publish_status}")
        if args.reel is not None:
            return _run_pipeline_reel(settings, result)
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
    raise SystemExit(asyncio.run(main()) or 0)
