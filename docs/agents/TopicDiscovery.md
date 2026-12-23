# TopicDiscovery

**Source:** `app/agent/topic_discovery.py`
**Entry point:** `await TopicDiscovery(settings).discover(pillar=None, limit=6, include_live=True, trend_signals=None, pillar_weights=None, hook_prior=None, fetch_feeds=False) -> list[TopicCandidate]`

## Responsibility

Generate and rank candidate topics across AgentOS's three editorial pillars (default target mix: **40% psychology/discipline, 35% AI/technology/future, 25% science/discoveries**) without fabricating trend data.

## Sources

1. **Evergreen catalog (`EVERGREEN_TOPICS`):** curated psychology, AI, and science topics with canonical queries/DOIs.
2. **OpenAlex live search:** 4 thematic queries (habits/motivation, attention/learning, neuroplasticity/sleep, quantum/deep-sea/exoplanets).
3. **arXiv live search:** recent `cs.AI` agent/reasoning/memory papers (only when pillar is AI or unspecified).
4. **Trusted RSS feeds (opt-in `fetch_feeds=True`):** NASA Science and Phys.org filtered by science/tech keywords.
5. **Manual trend signals:** JSON/CSV files from `data/trends.*`, `output/trends.*`, or `--trend-file`.

## Focus, curiosity, evidence and repeats (`app/agent/topic_signals.py`)

- **Focus:** with no pillar asked for, discovery searches `CONTENT_FOCUS` (default `ai_technology_future`; `all` restores the three-pillar mix). `--pillar` still overrides it.
- **Curiosity signals** (`DISCOVERY_LIVE_SIGNALS=true`, AI/tech only): Wikipedia pageviews for a watchlist of AI/technology articles plus AI titles from the day's most-read list. A signal needs at least 500 readers a day and a 20% rise over the previous four weeks; it carries the real figure and the article link. Requests go one at a time and stop at the first HTTP 429.
- **Evidence depth:** the top of the shortlist (at most 12) is checked against OpenAlex for cited (10+), non-retracted works with abstracts. A topic with none is dropped, because it would fail the fact check. A failed check leaves the depth unknown and keeps the topic. Deep evidence adds up to +0.6 to the score.
- **Repeats** (`DISCOVERY_ALLOW_REPEATS=false`): topics already produced in `output/*` (from `orchestrator_result.json`, `lesson.json`, or the folder name) are left out.

## Ranking

- Deduplicates normalized topic strings.
- Drops repeats, then scores each candidate via `AudienceIntelligence.assess_offline`:
  `0.65 * audience_score + 0.25 * evidence_score + 2.0 * confidence + trend/curriculum bonuses - evidence_gap penalty + pillar_weight_boost + hook_prior + evidence_depth_bonus`.
- Live-source exceptions are caught per source so offline evergreen candidates remain available.

## Used by

`ContentOrchestrator` (`--discover` / `--auto` without an explicit topic) and `POST /api/v1/topics/discover`.
