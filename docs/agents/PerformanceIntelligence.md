# PerformanceIntelligence

**Source:** `app/agent/performance_intelligence.py`
**Entry points:** `import_file(path)`, `load_videos()`, `analyze()`, `feedback_context()`, `create_experiment(...)`, `attach_video(...)`, `evaluate_experiment(id)`

## Responsibility

Import **real observed TikTok performance data** (manual TikTok Studio CSV/JSON exports), link rows back to AgentOS runs, compute shrunk growth insights, and evaluate controlled experiments. This is the **only** source of `observed_audience_performance` in AgentOS.

## Import & normalization

- Accepts flexible TikTok Studio column aliases, `MM:SS` durations, `"54%"` or `0.54` rates, and traffic-source splits.
- Links rows to `output/*/orchestrator_result.json` by `run_id` or title/hook similarity ≥ 0.72.
- Stores deduplicated records in `output/performance/videos.jsonl` and experiments in `output/performance/experiments.json`.
- **Durability:** writes use atomic temp-file + `os.replace`. Corrupt JSON/JSONL raises `ValueError` rather than silently resetting to empty and overwriting prior data.

## Growth index (`video_growth_index`, 0–10)

- Retention (40%): watch ratio (`avg_watch_time / duration`, scaled to 0.85) + completion rate (scaled to 0.55).
- Shares/1k views (25%, saturating at 25).
- Follows/1k views (20%, saturating at 15; omitted and renormalized when `new_followers` is `None`).
- Saves/1k views (15%, saturating at 30).

## Feedback safety

- `sufficient_data = False` until ≥ 5 imported videos; baseline 40/35/25 pillar weights held.
- Each bucket requires ≥ 3 videos; scores use Bayesian shrinkage (`prior_strength=3.0`) toward the global median.
- Pillar weights blend 70% baseline + 30% shrunk growth share, capped at ±10 percentage points (floor 0.15).

## Experiments

Four types (`same_topic_different_hooks`, `same_hook_different_storytelling`, `different_durations`, `different_pillars`). Returns `inconclusive` until every variant reaches `min_views_per_variant` (default 500); then declares the highest mean-growth-index winner.

## Known limitations

- Missing `duration_seconds` in an export defaults to `30.0` until linked to a run.
- Missing shares/saves columns default to `0` rather than `None`.
- Experiment comparison uses mean growth index above a view threshold without confidence intervals or sequential-testing correction.
