# ContentScout

**Source:** `app/agent/content_scout.py`
**Entry points:** `await ContentScout(settings).scout() -> ScoutResult`, `python -m app.cli --scout`, `POST /api/v1/topics/scout`

## Responsibility

Find the best next AI/technology reels and propose reel-ready angles (topic + 5-12 word hook + reason) for a person to choose from. The Scout never starts a reel: its result has `status="awaiting_human_choice"`. To make a pick, run `python -m app.cli "<angle>" --auto`.

## How it works

A ReAct loop (`ReActEngine`, at most 12 tool calls, 300 s). The model chooses what to look at and words the angles; the tools enforce the rules.

What the agent sees: each candidate with only tool-reported facts (source, curiosity figure, the paper's first abstract sentence, research keywords with evidence count and two example works, a rough audience estimate). Observations may run to 8,000 characters, so a full shortlist is never cut (the engine default of 1,800 cut a live one to 7 of 12). Every turn also carries a WORKING MEMORY of all candidates so far and the accepted angles, because the history shows only the latest steps.

| Tool | Does |
|---|---|
| `gather_candidates` | TopicDiscovery shortlist: AI/tech focus, Wikipedia curiosity signals, evidence depth, no repeats (see TopicDiscovery.md) |
| `search_fresh_research` | OpenAlex or arXiv search on a subject the model picks; results join the candidates |
| `check_evidence_depth` | Count of cited, non-retracted works with every keyword in title or abstract, with the best matches |
| `check_past_runs` | Whether `output/` already has a reel on the topic |
| `check_performance` | Hook types and pillar weights from imported TikTok results |
| `propose_angle` | Accepts an angle for a candidate, or refuses it with the reason |

`propose_angle` takes the angle (reel wording), the hook and a `research_query` (the technical keywords researchers use, e.g. "LLM sycophancy" for "why chatbots flatter you": everyday wording matches no titles or abstracts). It refuses: an unknown candidate id, a hook outside `HOOK_MIN_WORDS`-`HOOK_MAX_WORDS` (`arc.py`), an angle already proposed or already produced, a reason quoting a number the tools did not report, and a `research_query` with no cited work (a failed check is "unknown", not zero). Accepted picks keep the keywords and example works, and the Control Center shows them.

The final answer only orders accepted proposal ids. Sources, trend figures and evidence depth on each `ScoutPick` come from the candidate the tools found; anything else the model writes in `final` is ignored. Finishing is refused while no angle is accepted, or while fewer than 3 are accepted and candidates remain untried.

## Control Center

**Content Scout** (`/scout`, under Operations) runs the Scout in the background (`app/control_center/scouts.py`): a run with `execution_type="scout"`, files `output/<run_id>/scout.json` and `scout_result.json`, events on the usual `/api/v1/runs/{run_id}/stream`. The page shows the current stage and elapsed time, a plain-language activity feed (searches, evidence checks, refusals with their reason), accepted angles as soon as they are accepted (`scout.angle_accepted`), and every candidate considered. **Make this reel** opens New Run with the topic and pillar filled in; the person starts it. Only one scout runs at a time (HTTP 409 otherwise), and a run can be cancelled. Scout folders are re-indexed from their manifest after a restart and never count as produced topics. The New Run dialog lists the latest finished picks.

API: `POST /api/v1/scouts` (202), `GET /api/v1/scouts`, `GET /api/v1/scouts/{run_id}`, `POST /api/v1/scouts/{run_id}/cancel`. The synchronous `POST /api/v1/topics/scout` remains for scripts.

## Failures

- No provider and `ALLOW_OFFLINE_FALLBACK=false`: `LLMFailureError`, as for every agent.
- Provider fails mid-run: the angles accepted so far are returned with a note; if none were accepted, `LLMFailureError` naming ContentScout.
- `ScoutOfflinePolicy` (gather, then propose the top candidates as worded) runs only without a model, i.e. in the test suite.
