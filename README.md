# AgentOS

**AgentOS turns a topic into a fact-checked, narrated 9:16 short video, then waits for a person to approve it.**

You give it a question such as *"Why do octopuses have three hearts?"*. A team of agents researches it in published literature, writes a script that may only say what the sources support, checks every sentence against that evidence, and renders a 1080x1920 reel with voiceover and captions. Nothing is ever posted automatically.

```text
Topic -> TopicDiscovery -> ResearchAgent -> AudienceIntelligence -> ScriptAgent <-> QualityAgent -> ProductionAgent -> You approve
                            (ReAct, 6 sources)                         (up to 3 drafts)
```

A guide with diagrams, two real runs walked through step by step, and every test command: [`docs/How-AgentOS-Works.pdf`](docs/How-AgentOS-Works.pdf).

---

## Why it is different

Most AI video tools ask one model to write a script, and the result is often confident and wrong. AgentOS separates **writing** from **judging facts**:

| Idea | What it means |
|---|---|
| **Evidence first** | The ResearchAgent quotes findings word for word from paper abstracts into an **EvidenceGraph**. The script may only say what that graph supports. |
| **Many independent sources** | OpenAlex, Crossref, Semantic Scholar and arXiv are searched in parallel. Retracted papers are dropped. Two papers by the same team count as one source. |
| **Every sentence is checked** | With an AI fact check, one unsupported sentence fails the draft. Numbers that are not in the evidence are unsupported. |
| **Writer and editor loop** | The QualityAgent sends concrete notes ("Unsupported claim: ...", "hook too long") and the ScriptAgent rewrites, up to 3 drafts. |
| **Errors stop the run** | If the cloud model fails, the run stops with an error that names the agent. It never quietly switches to templates. |
| **A person decides** | Every output is `pending_human_approval` or `blocked_by_quality_gate`. |

Audience and creative scores can make a video *better*. They can never make a false sentence *pass*.

---

## Quick start (Windows)

Requirements: Python 3.12+ (developed on 3.15), Node.js 18+ for the web UI, and an API key for a text model.

```powershell
# 1. Install
py -m venv .venv-win
.venv-win\Scripts\python.exe -m pip install -r requirements.txt
cd frontend; npm install; cd ..

# 2. Configure: copy the example and add ONE text-model key
copy .env.example .env
#   LLM_PROVIDER=gemini      + GEMINI_API_KEY=...      (free tier, default)
#   LLM_PROVIDER=anthropic   + ANTHROPIC_API_KEY=...   (Claude, higher quality)

# 3. Check that everything works (free: no network, no API key used)
.venv-win\Scripts\python.exe -m pytest -q

# 4. Make a video
.venv-win\Scripts\python.exe -m app.cli "Why does sleep improve memory?" --auto --duration 30
```

The result goes to `output/<date-time>-pipeline-<topic>/`.

Or start the **Control Center** (API + web UI at http://127.0.0.1:8000):

```powershell
start.bat
```

---

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example)). `.env` is git-ignored: never commit it.

| Setting | Purpose |
|---|---|
| `LLM_PROVIDER` | `gemini`, `anthropic`, `openai` or `auto` (first provider with a key). Used for every text-reasoning step. |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | Free-tier Gemini, text only (default model `gemini-3.5-flash-lite`). |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` / `ANTHROPIC_EFFORT` | Claude (`claude-opus-5-5`). Effort `low` to `max` sets speed versus depth. |
| `ALLOW_OFFLINE_FALLBACK` | `false` (default): a failed model call stops the run. Only the test suite sets it to `true`. |
| `OPENAI_API_KEY` | Optional, for images, voice and vision. Do not put the Gemini key here. |
| `OPENALEX_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY` | Optional free keys. Without them these sources hit shared rate limits more often. |
| `DISCOVERY_CACHE_HOURS` | Reuse successful searches for this many hours (default 24, 0 = off). |

Images fall back from OpenAI to Pollinations to procedural drawing. Voice falls back from ElevenLabs to OpenAI to Windows SAPI. These are separate from the text model.

---

## Usage

```powershell
$py = ".venv-win\Scripts\python.exe"

& $py -m app.cli "<topic>" --research-only                 # research only: prints the ReAct trace and the brief
& $py -m app.cli "<topic>" --auto --no-media --duration 30 # stop after the quality gate (no images or video)
& $py -m app.cli "<topic>" --auto --duration 30            # full pipeline
& $py -m app.cli "<topic>" --auto --duration 30 --reel     # also animate the approved script as a motion reel
& $py -m app.cli --discover                                # rank topic ideas
& $py -m app.cli --reel                                    # render the built-in demo reel (no model)
& $py -m app.services.motion.inspect --latest              # check the newest reel: hook, pace, arc (no model)
& $py -m app.cli --evaluate-video <path.mp4>               # 12-dimension evaluation report
& $py -m app.cli "<topic>" --eval-iterations               # compare research budgets of 2/4/6/8 steps
& $py -m app.cli --import-analytics <export.csv>           # import TikTok Studio performance data
```

Run `& $py -m app.cli --help` for every option.

### What a run produces

| File | Written by | Contents |
|---|---|---|
| `react_trace.json` | ResearchAgent | Each thought, tool call and latency |
| `discovery_report.json` | ResearchAgent | Research questions, completion criteria, gaps, search log |
| `research_brief.json` | ResearchAgent | Verified claims, sources, limitations, confidence with reasons |
| `audience_assessment.json` | AudienceIntelligence | Audience scores, hook type, `evidence_gap` warning |
| `quality_report_<n>.json` | QualityAgent | Per-sentence fact check and issues for draft *n* |
| `evidence_graph.json` | QualityAgent | Sources, claims, links and metrics |
| `script.json` | ScriptAgent | The final beats |
| `orchestrator_result.json` | Orchestrator | Everything, plus `publish_status` |

---

## How it works

1. **TopicDiscovery** (`app/agent/topic_discovery.py`): uses your topic, or ranks candidates from an evergreen catalog and recent OpenAlex, arXiv and RSS signals.
2. **ResearchAgent** (`app/agent/research_agent.py`, `app/agent/discovery/`): a ReAct loop (think, call a tool, read the result). `discover` searches several sources in parallel, merges duplicates, checks retractions and screens relevance. `extract_evidence` quotes findings and limitations verbatim. It stops when the topic is answered by two independent sources, cross-checked, and a critical view was sought, or when more searching no longer helps.
3. **AudienceIntelligence** (`app/agent/audience_intelligence.py`): scores audience appeal and flags an `evidence_gap` when appeal is high but evidence is weak.
4. **ScriptAgent** (`app/agent/script_agent.py`): writes beats sized for 20, 30, 45 or 60 seconds, using only claims from the brief.
5. **QualityAgent** (`app/agent/quality_agent.py`, `evidence_graph.py`, `critic.py`): checks each sentence against the EvidenceGraph, looks for near-duplicates of past runs, and has a critic score pacing, hook and clarity. Failed drafts go back with notes.
6. **ProductionAgent** (`app/agent/production_agent.py`, `app/services/motion/`): art direction, one unique background per scene, voiceover, timed captions, and the MP4.
7. **You**: review in the Control Center's Approvals page. AgentOS has no code that publishes.

### Reel rules

They are defined once in `app/services/motion/arc.py`:

- Story arc: curiosity, context, discovery, escalation, payoff.
- Hook: 5-12 words, on screen 3-5 seconds.
- Narration: 140-160 words per minute (target 150).
- No background image is used in two scenes.

More detail: [`ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/agents/`](docs/agents/), [`docs/API_DESIGN.md`](docs/API_DESIGN.md).

---

## Project layout

```text
app/
  cli.py                  command-line entry point
  config.py, schemas.py   settings and shared Pydantic models
  agent/                  agents, llm.py (model client), evidence_graph.py
    react/                custom ReAct engine: registry, executor, stop controller
    discovery/            multi-source search, deduplication, judge, completion criteria
    creative/             post-render evaluation engine (12 dimensions)
  services/
    orchestrator.py       runs the pipeline
    motion/               reel renderer, captions, editorial rules, inspector
  api/, control_center/   FastAPI backend (SQLite, server-sent events)
frontend/                 React + TypeScript Control Center (Vite)
tests/                    pytest suite
docs/                     architecture, agent docs, API design, PDF guide
output/                   run folders (git-ignored)
```

---

## Testing

```powershell
.venv-win\Scripts\python.exe -m pytest -q                      # full suite, about 3 minutes
.venv-win\Scripts\python.exe -m pytest -q tests/test_discovery.py   # one component
cd frontend; npm test                                          # web UI (Vitest)
```

The suite never calls a paid or rate-limited model. `tests/conftest.py` clears the API keys and allows the offline fallback, and model behaviour is tested with mocks. As of 20 December 2026: **270 passed**.

| Component | Test files |
|---|---|
| LLM client (Gemini, Claude, failures) | `test_llm_providers.py`, `test_gemini_provider.py`, `test_loud_llm_failures.py` |
| Research discovery | `test_discovery.py` |
| Fact check | `test_evidence_graph.py` |
| Topic and audience | `test_topic_discovery.py`, `test_audience_intelligence.py` |
| Script and quality | `test_content_quality.py`, `test_visual_prompt.py` |
| Reel renderer and inspector | `test_motion_reel.py` |
| Evaluation engine | `test_evaluation_*.py`, `test_video_analyzer.py`, `test_creative_critic.py` |
| Self-improvement | `test_improvement_planner.py`, `test_revision_controller.py`, `test_version_evaluator.py` |
| Analytics | `test_performance_intelligence.py` |
| Control Center API | `test_control_center.py` |

---

## Rules contributors must keep

- **Facts:** the EvidenceGraph verifies every empirical statement. Creative or audience scores never relax a fact check. GitHub and Hacker News results are context and can never support a claim.
- **Human approval:** outputs are `pending_human_approval`, `draft_needs_review` or `blocked_by_quality_gate`. Never add automatic publishing.
- **Agent tools** go through `ToolRegistry` with typed Pydantic arguments and timeouts. Never add a shell, `eval` or `exec` tool.
- **Model failures are loud:** code that catches a model error must call `llm.offline_fallback(...)`, which raises unless fallback is explicitly allowed.
- **Security:** the Control Center and CORS stay bound to localhost. Keep `.env` out of git and never print key values.

---

## Known limitations

- Claims come from abstracts, not full papers.
- Source independence is judged by author names, so namesakes can be confused.
- Without API keys, OpenAlex and Semantic Scholar are often rate-limited.
- A rate-limited free model tier will stop runs. That is intended: AgentOS does not fake research.

Work in progress on the research side: [`docs/research/AgentOS-3.2-Phase1-Audit.md`](docs/research/AgentOS-3.2-Phase1-Audit.md).
