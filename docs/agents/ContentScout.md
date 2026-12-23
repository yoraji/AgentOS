# ContentScout

**Source:** `app/agent/content_scout.py`
**Entry points:** `await ContentScout(settings).scout() -> ScoutResult`, `python -m app.cli --scout`, `POST /api/v1/topics/scout`

## Responsibility

Find the best next AI/technology reels and propose reel-ready angles (topic + 5-12 word hook + reason) for a person to choose from. The Scout never starts a reel: its result has `status="awaiting_human_choice"`. To make a pick, run `python -m app.cli "<angle>" --auto`.

## How it works

A ReAct loop (`ReActEngine`, at most 12 tool calls, 300 s). The model chooses what to look at and words the angles; the tools enforce the rules.

| Tool | Does |
|---|---|
| `gather_candidates` | TopicDiscovery shortlist: AI/tech focus, Wikipedia curiosity signals, evidence depth, no repeats (see TopicDiscovery.md) |
| `search_fresh_research` | OpenAlex or arXiv search on a subject the model picks; results join the candidates |
| `check_evidence_depth` | Count of cited, non-retracted OpenAlex works for a topic |
| `check_past_runs` | Whether `output/` already has a reel on the topic |
| `check_performance` | Hook types and pillar weights from imported TikTok results |
| `propose_angle` | Accepts an angle for a candidate, or refuses it with the reason |

`propose_angle` refuses: an unknown candidate id, a hook outside `HOOK_MIN_WORDS`-`HOOK_MAX_WORDS` (`arc.py`), an angle already proposed or already produced, a reason quoting a number the tools did not report, and an angle with no cited research (a failed check is "unknown", not zero).

The final answer only orders accepted proposal ids. Sources, trend figures and evidence depth on each `ScoutPick` come from the candidate the tools found; anything else the model writes in `final` is ignored. Finishing is refused while no angle is accepted, or while fewer than 3 are accepted and candidates remain untried.

## Failures

- No provider and `ALLOW_OFFLINE_FALLBACK=false`: `LLMFailureError`, as for every agent.
- Provider fails mid-run: the angles accepted so far are returned with a note; if none were accepted, `LLMFailureError` naming ContentScout.
- `ScoutOfflinePolicy` (gather, then propose the top candidates as worded) runs only without a model, i.e. in the test suite.
