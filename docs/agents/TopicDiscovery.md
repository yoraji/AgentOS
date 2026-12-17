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

## Ranking

- Deduplicates normalized topic strings.
- Scores each candidate via `AudienceIntelligence.assess_offline`:
  `0.65 * audience_score + 0.25 * evidence_score + 2.0 * confidence + trend/curriculum bonuses - evidence_gap penalty + pillar_weight_boost + hook_prior`.
- Live-source exceptions are caught per source so offline evergreen candidates remain available.

## Used by

`ContentOrchestrator` (`--discover` / `--auto` without an explicit topic) and `POST /api/v1/topics/discover`.
