# AgentOs — Project Report

**Date:** December 12, 2026
**Project:** AgentOs 3.0 — Audience Growth Intelligence & ReAct Multi-Agent TikTok Content Platform
**Status:** Core 3.0 pipeline + Audience Growth Intelligence verified; 3.1 Evaluation Engine **Phases 1–2 implemented** — runnable offline MP4 evaluation via `python -m app.cli --evaluate-video <path>` (see **Section 15** for current status; agent docs in `docs/agents/`, API design in `docs/API_DESIGN.md`). Earlier sections are historical session logs.

---

## 1. What Changed in This Session

1. **Built a custom ReAct (Reasoning + Acting) engine** (`app/agent/react/`) implementing all six required components: LLM Client, Context Builder, Tool Registry, Tool Executor, Observation Handler, and Stop Controller.
2. **Implemented the four-agent pipeline:**
   - **Research Agent (ReAct Orchestrator):** searches live arXiv papers, verifies metadata, extracts abstract-supported claims and limitations, scores audience relevance, and returns a structured `ResearchBrief` with source URLs and confidence.
   - **Script Agent:** turns the `ResearchBrief` into a grounded, source-faithful Sensei explainer script (`LessonPackage`).
   - **Quality Agent:** fact-checks every sentence and number against the retrieved evidence, detects duplicate topics across past runs, evaluates pacing/clarity, and blocks unapproved scripts from production.
   - **Production Agent:** generates full-bleed cinematic anime metaphor illustrations (cover + per-beat scenes), voiceover, and the 1080×1920 MP4 — stopping at `pending_human_approval`.
3. **Rebuilt the visual layer** after visual-quality feedback: removed the pasted-on character cutout and plain black diagram boxes. Every poster and video beat is now a full-bleed cinematic anime illustration with editorial typography over soft gradient scrims.
4. **Exposed new interfaces:** `POST /api/v1/research`, `POST /api/v1/agents/run`, and CLI flags `--research-only` and `--auto`.

---

## 2. Answers to the Six ReAct Design Questions

### 1) How does the agent alternate between Thought, Action, and Observation?
`ReActEngine.run()` (`app/agent/react/engine.py`) runs a strict turn loop:
- **Thought + Action:** Each turn, the decision-maker (LLM via `LLMClient` when `OPENAI_API_KEY` is set, or the state-driven `ResearchOfflinePolicy` when keyless) returns a validated `ReActDecision` containing `thought`, `action`, and `arguments` — or a `final` payload.
- **Action execution:** `ToolExecutor.execute()` validates and runs exactly one named tool.
- **Observation:** `ObservationHandler.record()` appends a `ReActStep(thought, action, arguments, observation, status, latency_ms)` to `ReActState.steps`.
- The next turn's context includes this history, so reasoning is explicitly conditioned on prior observations until a `final` decision or stop condition occurs.

### 2) How does it decide which tool to call next?
- **With an LLM:** `ContextBuilder` injects the JSON schemas of all registered tools from `ToolRegistry.describe()` into the system prompt. The LLM picks the next tool and arguments based on the task and what is still missing from the execution history.
- **Keyless (deterministic policy):** `ResearchOfflinePolicy.decide()` inspects `state.artifacts` and chooses the next missing step: no papers → `search_arxiv`; unverified paper → `fetch_paper`; no claims → `extract_claims`; no relevance score → `assess_relevance`; otherwise → `final`.

### 3) How does it use observations to modify its next action?
- `ContextBuilder.user_prompt()` serializes recent `ReActStep` observations (including errors) into the next decision prompt.
- Full structured tool payloads are stored in `state.artifacts` (e.g., `papers`, `fetched`, `claims`, `relevance`), so subsequent tools and the final synthesizer use real retrieved data rather than relying on truncated text.
- If a tool fails (network timeout, empty search, invalid ID), the observation carries the error message, and the agent adapts (e.g., retries with a simpler `cat:cs.AI AND all:agent` query instead of giving up).

### 4) How do you prevent infinite reasoning/action loops?
`StopController` (`app/agent/react/stop.py`) enforces three independent guards:
1. **Iteration cap:** `max_iterations` (default 8, hard-clamped to 10).
2. **Wall-clock deadline:** default 150 seconds per ReAct run.
3. **Repeated-action detector:** if the exact same `(action, arguments)` pair is called 3 times in a row, the loop halts with `repeated_action_loop_detected`.
Additionally, the script revision loop between `ScriptAgent` and `QualityAgent` is capped at 3 drafts, and every tool has its own `asyncio.wait_for` timeout.

### 5) How do you distinguish between a successful tool execution and a successful task completion?
- **Tool success (`ToolResult.ok == True`):** the tool ran without raising and returned data. A single tool succeeding does **not** end the task.
- **Task completion:** occurs only when the decision-maker returns `final` (validated downstream against the `ResearchBrief` schema), or when the stop controller halts the loop (`stop_reason` records which happened: `final_answer`, `max_iterations_reached`, etc.).
- At the pipeline level, even an approved script and rendered video are **not** considered publishable: `publish_status` stays `pending_human_approval` until a human approves it.

### 6) How would you implement this architecture using an LLM, tools, and an execution loop?
Implemented directly in Python + Pydantic + httpx under `app/agent/react/`:
- **LLM Client:** `app/agent/llm.py` (JSON-mode chat completions with schema-repair retry).
- **Context Builder:** `app/agent/react/context.py`.
- **Tool Registry:** `app/agent/react/registry.py`.
- **Tool Executor:** `app/agent/react/executor.py`.
- **Observation Handler:** `app/agent/react/observation.py`.
- **Stop Controller:** `app/agent/react/stop.py`.
- **State & Engine:** `app/agent/react/state.py` and `app/agent/react/engine.py`.

**Note on LangGraph / external services:** LangGraph, Tavily, Firecrawl, PostgreSQL, and Redis were **not** added as dependencies because they are not in `requirements.txt` and the six ReAct components map cleanly onto explicit, dependency-free Python classes. Each component corresponds 1:1 to a LangGraph node (`decide` → conditional edge → `execute_tool` → `observe` → `decide`), so migrating to LangGraph later only requires wrapping these classes as graph nodes.

---

## 3. Security Model

- **No arbitrary code execution:** The LLM can only request tool names present in `ToolRegistry`. There is no shell, subprocess, `eval`, or `exec` tool exposed to agents.
- **Pydantic argument validation:** Every tool declares an `args_model` (e.g., `FetchPaperArgs` enforces `arxiv_id` format `^\d{4}\.\d{4,5}(v\d+)?$`). Invalid arguments are rejected before the handler runs.
- **Errors become observations:** Tool exceptions and validation errors are caught by `ToolExecutor` and returned as `ERROR: ...` observations so the agent can recover without crashing.
- **Source tracking:** Every `VerifiedClaim` stores `source_url` plus verbatim `evidence` from the paper abstract.
- **Human approval gate:** `ProductionAgent` and `ContentOrchestrator` always output `publish_status = "pending_human_approval"` (or `blocked_by_quality_gate`). Nothing is auto-published.

---

## 4. Pipeline & Tools

| Agent | Role | Tools / Checks |
|------|------|----------------|
| **Research Agent** | ReAct discovery & verification | `search_arxiv` (live arXiv Atom API), `fetch_paper` (canonical metadata + abstract), `extract_claims` (claims + limitations with verbatim quotes), `assess_relevance` (0–1 audience score) |
| **Script Agent** | Grounded scriptwriting | `ResearchBrief` → 4-beat `LessonPackage` (hook → finding → limitation/case study → takeaway), third-person attribution, pacing-aware tightening |
| **Quality Agent** | Fact-check, dedupe, evaluation | Number & evidence-overlap fact-check per sentence, `difflib` duplicate check across `output/*/lesson.json`, `LessonCriticAgent` pacing/clarity review |
| **Production Agent** | Visuals, voice, video | `LessonArtDirector`, `CinematicImageService` (OpenAI / Pollinations / procedural dojo-scroll), `PosterRenderer`, `TTSService`, `VideoRenderer` (per-scene illustrated MP4) |

### Structured Research Output (`ResearchBrief`)
```json
{
  "topic": "From Vibe-Coding to Verified-Coding ... (cs.AI)",
  "title": "Verified-Coding: What New AI Research Shows",
  "sources": [{"url": "https://arxiv.org/abs/2612.16993v1", "published": "2026-12-10", "relevance": 0.98}],
  "verified_claims": [{"claim": "...", "source_url": "https://arxiv.org/abs/2612.16993v1", "evidence": "..."}],
  "limitations": ["..."],
  "audience_relevance": "...",
  "content_angles": ["..."],
  "suggested_hook": "Can AI write code that is actually verified, not just tested?",
  "confidence": 0.92
}
```

---

## 5. Visual Overhaul (Full-Bleed Metaphor Scenes)

Following feedback that the earlier card layout looked like a slide template:
- **Removed:** pasted-on static `sensei.png` cutout, plain black 3-box diagram strip, heavy black quote boxes, and the geometric "pawn" fallback figure.
- **Added:**
  - `BEAT_VISUALS` (`app/agent/educator_persona.py`): cinematic anime film-still prompts for every beat of all 10 curriculum topics, with a shared `SENSEI_CHARACTER_ANCHOR` for character consistency.
  - `PosterRenderer.render_poster()`: full-bleed 9:16 cinematic artwork, gold tracked kicker, bold editorial hook (white + crimson accent line), an unobstructed middle band, and a clean lower-third takeaway over soft gradient scrims.
  - `PosterRenderer.render_video_overlay()` + `VideoRenderer`: each video beat uses its own illustrated anime scene with smooth zoompan, fade transitions, crisp RGBA text/scrim overlay, and a safe-zone progress bar.
  - Procedural fallback now draws an atmospheric dojo with an unfurled glowing scroll instead of a geometric figure.

---

## 6. Bugs Found and Fixed During Verification

1. **arXiv boolean query encoding:** Passing literal `+` (`cat:cs.AI+AND+all:agent`) through `httpx` encoded `+` as `%2B`, returning 0 results. Switched to space-separated boolean queries (`cat:cs.AI AND all:agent`) and added polite delays + 1 network retry.
2. **Pollinations 503 backoff ignored:** The free tier returned `503 "Retry after 10s"`, but the client only waited 4s before falling back. `_parse_retry_after` now parses both `every N seconds` and `Retry after Ns`, with up to 4 attempts inside the 105s total budget.
3. **Black video frames:** `render_video_overlay()` took `.getchannel("A")` from an alpha-composited opaque image (alpha = 255 everywhere), creating an opaque black curtain over the video. Fixed by building the overlay directly from `_scrim_layer()`.
4. **Domain leakage in scripts:** Hardcoded "multi-image" phrasing appeared when researching a coding paper. `ScriptAgent` and `ResearchAgent` now derive domain phrasing, hooks, angles, takeaways, and metaphors dynamically from the paper.
5. **Claim extraction edge cases:** Added `"we instantiate"`, `"case study"`, and `"division of labor"` contribution markers; prevented contribution sentences from being tagged as limitations; capped claim length to 380 chars.
6. **Offline pacing revisions:** `ScriptAgent` now tightens leads and claims when `QualityAgent` flags pacing drift.

---

## 7. Verification Results (Real End-to-End Runs)

### Full Pipeline CLI Run (Live arXiv + Live Flux Illustrations + MP4)
- **Command:** `.venv/bin/python -m app.cli "Find recent AI coding software engineering research" --auto --seed 33`
- **ReAct:** 4 tool calls → `stop=final_answer`
- **Source:** `https://arxiv.org/abs/2612.16993v1` (*From Vibe-Coding to Verified-Coding*, published 2026-12-10), confidence **0.92**
- **Quality gate:** `approved=True` (fact-check **10.0**, originality **9.5**, script **9.06**)
- **Output folder:** `output/20261212-095701-pipeline-find-recent-ai-coding-software-eng/`
  - `tiktok_lesson.png` — 1080×1920 cinematic anime poster (9/9 visual checks passed, visually inspected)
  - `frames/scene_0.png` … `scene_3.png` — 4 full-bleed Flux anime illustrations (visually inspected)
  - `final.mp4` — 1080×1920 H.264 MP4; frame at 7s visually inspected after fixing overlay alpha

### Quality Gate Blocking Verified
- Re-running the same MI-MMSearch topic was blocked by the duplicate detector (`originality=4.0`, `publish_status=blocked_by_quality_gate`).
- An over-budget 96-word draft was blocked for pacing drift before tightening was fixed.

### Live FastAPI Server (`127.0.0.1:8000`)
- `GET /health` → `200 OK`
- `POST /api/v1/research` ("Find recent AI memory research") → `200 OK`, 4 tool calls, source `https://arxiv.org/abs/2612.17197v1`, confidence **0.96**
- `POST /api/v1/agents/run` (`produce_media=false`) → `200 OK`, `approved=True`, `publish_status=pending_human_approval`
- **Security test:** calling unregistered `shell_exec` → blocked (`Unauthorized or unknown tool`).
- **Stop test:** `StopController` at 10 iterations → `max_iterations_reached (10)`.

---

## 8. How to Run

```bash
source .venv/bin/activate

# 1. ReAct Research Agent only (prints Thought -> Action -> Observation trace + brief)
python -m app.cli "Find recent AI agent research developments" --research-only

# 2. Full pipeline: Research -> Script -> Quality -> Production (cover + scenes + MP4)
python -m app.cli "Find recent AI coding software engineering research" --auto

# 3. Fast pipeline check without media generation
python -m app.cli "Find recent AI memory research" --auto --no-media

# 4. Single-topic lesson poster (no research phase)
python -m app.cli "What is an AI context window?" --image

# 5. Start the API server (docs at http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload
```

---

## 9. Current Limitations & Next Steps

- **Voice:** Without `OPENAI_API_KEY` or ElevenLabs keys, videos use an ambient pad rather than spoken narration.
- **Free image tier latency:** Keyless Pollinations enforces a 45s/IP cooldown and occasional 503 capacity limits; generating 1 cover + 4 scenes can take ~2–3 minutes when throttled. Adding `OPENAI_API_KEY` switches to `gpt-image-1`.
- **Character consistency:** Text anchors keep the Sensei's appearance close across scenes, but exact face consistency requires a reference-image model (e.g., OpenAI image edits or a LoRA/IP-Adapter).
- **Next steps:**
  1. Add `OPENAI_API_KEY` / ElevenLabs keys for LLM ReAct decisions and spoken narration.
  2. Optional LangGraph wrapper around `ReActEngine` if multi-agent checkpointing/visual graphs are needed.
  3. Add PostgreSQL/pgvector memory for cross-run semantic deduplication and Langfuse tracing.
  4. Build the human-approval dashboard and official TikTok Content Posting API integration.

---

## 10. Bug Fix Report: `LessonBeat.visual_prompt` Validation Error

### 1. Root Cause
- `LessonBeat.visual_prompt` enforces `max_length=500` (`app/schemas.py:62`).
- `EducatorAgent._compose_offline()` (`app/agent/educator_agent.py:145-149`) built beat prompts by concatenating `scene_template + SENSEI_CHARACTER_ANCHOR (168 chars) + ANIME_FILM_STYLE (261 chars)`.
- Those two style anchors alone consumed **431 characters**, pushing the combined prompts to **501–558 characters** (e.g., Context Window hook = 536, explanation = 558, takeaway = 528).
- Passing the unnormalized string into `LessonBeat(...)` at `educator_agent.py:229` raised `ValidationError` before production could start.
- The online LLM path (`_draft_lesson` / `ScriptAgent.write`) had the same exposure if the LLM's repair retry still returned a prompt > 500 chars. `LessonArtDirector._brief_from_scene` also duplicated the character/style anchors when they were already present in the beat prompt.

### 2. Files Modified
- **Added `app/agent/prompt_utils.py`:** structure-aware `normalize_visual_prompt()` and `normalize_lesson_payload()` (`MAX_VISUAL_PROMPT_LENGTH = 500`).
- **`app/agent/educator_agent.py`:** normalizes offline `scene_prompts` and passes `preprocess=normalize_lesson_payload` on the online LLM path.
- **`app/agent/script_agent.py`:** replaces blind `[:490]` slicing with `normalize_visual_prompt()` and passes `preprocess=normalize_lesson_payload` online.
- **`app/agent/llm.py`:** added optional `preprocess` callback applied to parsed JSON before Pydantic validation (default `None`; existing callers unchanged).
- **`app/agent/art_director.py`:** `_brief_from_scene()` no longer duplicates the Sensei anchor or anime style if already present in the beat prompt.
- **`app/agent/educator_persona.py`:** documents the 10–480 character budget in `EDUCATOR_SYSTEM_PROMPT` (and `SCRIPT_SYSTEM_PROMPT`).
- **Added `tests/test_visual_prompt.py`:** 6 standard-library `unittest` tests (no new dependencies).

### 3. Solution Implemented
`normalize_visual_prompt()` replaces verbose character/style anchors with compact canonical equivalents (e.g., 168→95 chars for the Sensei, 261→84 chars for the style), strips redundant layout filler, deduplicates clauses, and preserves the core scene action plus mandatory negative constraints (`no text`, `no watermark`, `no border`). If a custom prompt is still over 500 chars, it packs whole comma-separated visual clauses by priority and trims only at word boundaries as a last resort — never mid-word. Pydantic validation and the 500-char schema limit remain fully enforced.

### 4. Why This Beats Raising the Character Limit
- Raising the limit would hide prompt bloat: verbose, duplicated style anchors dilute the actual scene description sent to the image model and waste tokens/latency.
- Normalizing keeps prompts concise (Context Window prompts dropped from 536–558 chars to **259–349 chars**) while preserving subject, action, style, aspect ratio, and negative constraints, and keeps a strict contract for downstream consumers.

### 5. Tests Run
`.venv/bin/python -m unittest discover -s tests -v` → **6/6 OK** (~8.7s):
1. Normal prompt accepted unchanged.
2. Oversized prompt (>500 chars) normalized and validated.
3. Essential visual instructions preserved + idempotency.
4. Offline generation valid across all 10 curriculum topics + fallback at 20/30/45/60/75s.
5. Online LLM generation (mocked planner/writer/critic) normalizes oversized prompts before validation without repair loops.
6. `LessonPipeline` produces a valid 1080×1920 PNG passing all 9 quality checks and valid `Storyboard` scenes.

### 6. Original Command Result
- `.venv/bin/python -m app.cli "What is an AI context window?" --image` → **succeeded in ~14.7s**.
- Provider: `pollinations:flux`; **9/9 quality checks passed** (min contrast 11.53:1).
- Output: `output/20261212-103249-lesson-what-is-an-ai-context-window/tiktok_lesson.png` (visually inspected).

---

## 11. Evidence Graph & Iteration Evaluation

### Architecture (Four-Agent Pipeline Unchanged)
Added `app/agent/evidence_graph.py` (`EvidenceGraph`) and wired it into the existing **Research Agent** and **Quality Agent** without adding agents or modifying `ReActEngine`.

**Node types:** `SOURCE` (arXiv paper + abstract), `CLAIM` (verbatim abstract claim), `LIMITATION` (verbatim abstract limitation), `STATEMENT` (generated script sentence).
**Edge types:**
- `REPORTS`: `SOURCE → CLAIM / LIMITATION`
- `LIMITS`: `LIMITATION → CLAIM`
- `CORROBORATES`: `CLAIM ↔ CLAIM` across **distinct source URLs** (similarity ≥ 0.38, matching polarity)
- `SUPPORTS` / `REFUTES`: `CLAIM / LIMITATION / SOURCE → STATEMENT`

**Statement verification:** per-source number consistency (a number from Paper A cannot validate a claim about Paper B), polarity-conflict detection (positive capability claims vs reported failures), content-token F1 + sequence similarity, rhetorical-question/connector framing detection, and a corroboration boost when ≥2 independent sources support a statement.

**Files added/modified:**
- Added `app/agent/evidence_graph.py` and `tests/test_evidence_graph.py`.
- `app/schemas.py`: `EvidenceNode`, `EvidenceEdge`, `EvidenceMetrics`, `StatementVerification`, `EvidenceGraphData`; optional `evidence_graph` / `evidence_metrics` on `ResearchBrief`, `ResearchResponse`, and `QualityReport`.
- `app/agent/research_agent.py`: `EvidenceGraph.from_artifacts()` preserves true per-paper source URLs for every claim and limitation; `ResearchOfflinePolicy` uses spare ReAct iterations (budget ≥ 7) to verify a second paper for cross-checking; early-stop fallback extracts claims if the loop halts right after `fetch_paper`.
- `app/agent/quality_agent.py`: verifies each script sentence through `EvidenceGraph.verify_statement()` and returns `evidence_metrics` + `evidence_graph`.
- `app/services/orchestrator.py` & `app/cli.py`: persists `evidence_graph.json` per run, appends cross-run metrics to `output/evidence_metrics.jsonl`, and adds `--eval-iterations` (writes `output/iteration_evaluation_<slug>.json`).

### Measured Answers to the Four Questions

#### 1. How much research evidence can you retrieve?
- Each `search_arxiv` call retrieves **4 candidate papers**.
- With a 4-call budget: **1 paper verified**, yielding **1–3 verbatim claims** and **up to 3 limitations**.
- With a 6–8-call budget: **2 papers verified**, yielding up to **5 claims** and **3 limitations** (verified live: MI-MMSearch `2612.17347v1` + Agentic Web `2612.16953v1` → 5 claims, 3 limitations; Membrane Intelligence `2612.17197v1` + DriveVerse `2612.17071v1` → 2 claims, 3 limitations).

#### 2. How accurately can you verify claims?
- On grounded offline scripts, graph verification achieved **100% accuracy** on final runs (5/5 and 6/6 statements linked to exact source nodes; fact-check score **10.0/10**).
- Adversarial unit tests confirmed it rejects:
  - Invented numbers (`9999 questions`, `99.9% accuracy`) — even when the number appears in a *different* paper in the graph.
  - Polarity reversals (`"perfectly solve multi-image reasoning... eliminate performance degradation"` → `REFUTES` edge).
  - Fabricated off-topic claims (`"Quantum teleportation chips cure all human diseases"`).

#### 3. How often does the system produce unsupported statements?
- **Final live runs:** **0% unsupported statements** (`unsupported_rate = 0.0`).
- **During evaluation:** two false-positive classes were caught and fixed — rhetorical hook questions (`"Can AI agents really reason...?"`) and short discourse connectors (`"But there is a catch."`), which are framing rather than factual assertions.
- **Caveat:** when the second retrieved paper is only loosely related (e.g., VLM judges vs multimodal search), `corroborated_claims = 0` and `evidence_coverage = 0.5`. Every run now logs its exact rate to `output/evidence_metrics.jsonl` for continuous tracking.

#### 4. Whether additional ReAct iterations actually improve results?
Live `--eval-iterations` benchmark (budgets 2, 4, 6, 8):

| Task | Budget | Calls Used | Sources Verified | Claims | Corroborated | Unsupported Rate | Accuracy | Stop Reason |
|------|--------|------------|------------------|--------|--------------|------------------|----------|-------------|
| Multimodal reasoning | 2 | 2 | 1 | 2 | 0 | 0% | 1.00 | `max_iterations_reached` |
| Multimodal reasoning | 4 | 4 | 1 | 2 | 0 | 0% | 1.00 | `max_iterations_reached` |
| Multimodal reasoning | 6 | 4 | 1 | 2 | 0 | 0% | 1.00 | `final_answer` |
| Multimodal reasoning | 8 | 6 | 2 | 5 | 0 | 0% | 1.00 | `final_answer` |
| Coding / verification | 2 | 2 | 1 | 1 | 0 | 20% | 0.80 | `max_iterations_reached` |
| Coding / verification | 4 | 4 | 1 | 1 | 0 | 20% | 0.80 | `max_iterations_reached` |
| Coding / verification | 6 | 4 | 1 | 1 | 0 | 20% | 0.80 | `final_answer` |
| Coding / verification | 8 | 6 | 2 | 4 | 0 | **0%** | **1.00** | `final_answer` |

**Conclusion:**
- Budgets 1–4 establish single-source grounding; going from 4 → 6 calls lets the agent finish cleanly (`final_answer`) without changing evidence volume.
- Budgets 7–8 unlock a second verified source. On the coding task this **cut unsupported statements from 20% → 0%**; on the multimodal task it increased claim count (2 → 5) without adding corroboration because the second paper was off-topic.
- **Takeaway:** extra iterations help only when retrieval precision is high; defaulting to **8** gives cross-source checking when needed, with a hard cap preventing wasted loops.

### Verification
- `.venv/bin/python -m unittest discover -s tests -v` → **12/12 OK** (6 visual-prompt + 6 Evidence Graph tests).
- Full pipeline (`.venv/bin/python -m app.cli "Find recent AI agent planning research" --auto --no-illustrations --seed 55`) → 6 ReAct calls, 2 sources verified, Quality approved (`fact=10.0`, `originality=9.5`, `script=9.06`), 5/5 statements supported, `publish_status=pending_human_approval`.

---

## 12. AgentOs 3.0 — Audience Growth Intelligence

**Editorial identity:** *"Understand yourself. Discover the future. Become more."*
**Primary objective:** grow a large English-speaking TikTok audience with engaging, verified, faceless cinematic anime videos — optimizing for **audience growth**, not paper count or video volume.

### 1. Architecture Changes

The four-agent architecture, custom `ReActEngine`, `EvidenceGraph`, Pydantic validation, FastAPI/CLI interfaces, and human approval gate are preserved. Three modular capabilities were added around the existing agents:

```text
Topic Discovery (app/agent/topic_discovery.py)
  ├─ Evergreen multi-pillar catalog (40% psychology / 35% AI & future / 25% science testing targets)
  ├─ Live scholarly search (OpenAlex) + recent AI preprints (arXiv)
  ├─ Optional trusted publication RSS feeds (NASA / Phys.org)
  └─ Real manual trend signals (JSON/CSV import; never fabricated)
        ↓
Research Agent (ReAct Orchestrator)
  ├─ AI preprint route: search_arxiv → fetch_paper → extract_claims → assess_relevance
  └─ General topic route: search_references → fetch_reference → extract_reference_claims → assess_relevance
        ↓
Evidence Graph (per-source URLs, verbatim claims/limitations, corroboration, statement verification)
        ↓
Audience Intelligence (app/agent/audience_intelligence.py)
  └─ AudienceAssessment: 6 audience dimensions + optional trend + separate evidence_score + risks
        ↓
Script Agent (retention-oriented, 20s / 30s / 45s / 60s)
  └─ 1–2s hook → progressive explanation/metaphor → pattern change / example / limit → payoff + natural CTA
        ↓
Quality Agent (EvidenceGraph verification + dedupe + retention/cliché/pacing critic)
        ↓
Production Agent (full-bleed cinematic anime Sensei poster + scenes + voice + 1080×1920 MP4)
        ↓
Human Approval (publish_status="pending_human_approval"; nothing auto-publishes)
        ↓
Performance Intelligence (app/agent/performance_intelligence.py)
  ├─ Manual TikTok Studio CSV/JSON import linked back to AgentOs runs
  ├─ Normalized growth metrics + Bayesian-shrunk insights (min sample guard)
  └─ Controlled experiments → feedback into Topic Discovery & hook selection
```

**Non-paper topics are now first-class:** previously, `ResearchAgent` forced every query into `cat:cs.AI` on arXiv, so a psychology or space-science topic retrieved irrelevant AI papers. It now routes general topics through keyless **OpenAlex** (`https://api.openalex.org/works`), retrieving real peer-reviewed DOIs, venues, citation counts, and verbatim abstracts — including pinned foundational reviews (e.g., Steel 2007 on procrastination, Gollwitzer 1999 on if-then plans, Lally 2010 on habits). No new dependencies or paid APIs were added.

### 2. New Files and Modified Files

**New modules:**
- `app/agent/audience_intelligence.py` — editorial identity, pillar targets, transparent `AudienceIntelligence` scoring (offline rubric + optional LLM path), trend matching, risk/evidence-gap flagging.
- `app/agent/reference_sources.py` — OpenAlex client, abstract reconstruction, claim/limitation extraction, `EVERGREEN_TOPICS` catalog, general `ResearchBrief` synthesis.
- `app/agent/topic_discovery.py` — multi-source `TopicDiscovery` (evergreen, OpenAlex, arXiv, optional RSS, manual trend JSON/CSV), deduplication, pillar-balanced ranking.
- `app/agent/performance_intelligence.py` — TikTok CSV/JSON import, run linking, normalized metrics, `video_growth_index`, shrunk feedback analysis, controlled experiments.

**New tests (stdlib `unittest`, zero new dependencies):**
- `tests/test_audience_intelligence.py` (7 tests)
- `tests/test_topic_discovery.py` (5 tests)
- `tests/test_performance_intelligence.py` (5 tests)

**Modified files:**
- `app/schemas.py` — `ContentPillar`, `HookType`, `TrendSignal`, `AudienceAssessment`, `TopicCandidate`, `VideoPerformance`, `PerformanceInsights`, `ContentExperiment`, `ExperimentVariant`, `ExperimentType`, growth API request models; optional growth metadata on `LessonPackage`; `audience` + discovery fields on `OrchestrateRequest`/`OrchestrateResponse`.
- `app/agent/research_agent.py` — registered `search_references`, `fetch_reference`, `extract_reference_claims` (Pydantic-validated); domain routing in `ResearchOfflinePolicy`; generalized `assess_relevance` and `_paper_rank`.
- `app/agent/react/context.py` — ReAct system prompt documents arXiv vs scholarly-reference routing.
- `app/agent/script_agent.py` — 20/30/45/60s beat layouts, pillar-aware attribution/hashtags/CTAs, speakable claim extraction, pattern-change beat, audience-context injection.
- `app/agent/quality_agent.py` — verifies sentences **per beat** (preserving beat boundaries and types).
- `app/agent/evidence_graph.py` — transparent handling of rhetorical hooks (number-free `hook` beat or `?`) and prescriptive imperative takeaways (`framing_kind="prescriptive_advice"`); numeric and polarity checks remain strict.
- `app/agent/critic.py` & `app/agent/educator_persona.py` — retention-focused hook scoring (questions *and* declarative myth/stake hooks), banned motivational clichés/engagement bait, payoff/CTA and pattern-change checks, expanded jargon list.
- `app/services/orchestrator.py` — integrates discovery, audience assessment, recommended durations, evidence-gap warnings, and `audience_metrics.jsonl` logging.
- `app/cli.py` & `app/api/routes.py` — new discovery, audience, analytics, insights, and experiment commands/endpoints.

### 3. Data Models and Scoring Methodology

**`AudienceAssessment`** contains: `topic`, `content_pillar`, `target_audience`, `audience_problem`, `emotional_angle`, `suggested_hook`, `hook_type`, the 8 dimension scores, `audience_score`, `evidence_score`, `confidence`, `score_reasons`, `risks`, `evidence_gap`, `recommended_duration_seconds`, `trend_source`, and `is_virality_prediction=False`.

**Audience dimensions (0–10):**

| Dimension | Weight | What it measures |
|---|---|---|
| `curiosity_potential` | 0.22 | Information-gap tension, questions, paradox/misconception cues |
| `audience_relevance` | 0.20 | Everyday stakes (habits, focus, study, work, future, relationships) |
| `practical_value` | 0.16 | Actionable rules, techniques, steps the viewer can apply today |
| `shareability_potential` | 0.16 | Social currency, identity resonance, send-to-a-friend value |
| `emotional_appeal` | 0.14 | Awe, self-recognition, aspiration, relatable struggle |
| `accessibility` | 0.12 | B1–B2 spoken-English clarity; penalizes unexplained jargon |
| `trend_relevance` | 0.12 | **Only** computed from real `TrendSignal` data (`None` otherwise; weights renormalize) |

- `audience_score` is the weighted mean of available audience dimensions. **It is an editorial hypothesis, never a virality prediction.**
- `evidence_score` (0–10) is **completely separate from popularity**: verified source count, extracted claims, cross-source corroboration, documented limitations, `unsupported_rate`, and research confidence.
- `evidence_gap = True` when `audience_score ≥ 7.0` and `evidence_score < 6.0` (or `evidence_score < 4.0`). The orchestrator records a `WARNING evidence_gap` on the quality report; audience appeal can never relax Evidence Graph verification.
- `confidence` (0–1) rises only with real inputs (verified brief +0.25, real trend signal +0.10, corroborated claims +0.08).
- **Risk flags:** mental-health sensitivity (never diagnosis/advice), absolute/sensational wording, pop-neuroscience myths, deterministic AI/job predictions, missing limitations.

**Performance scoring (`video_growth_index`, 0–10):**
- Retention (40%): average watch ratio (`avg_watch_time / duration`, scaled to 85%) + completion rate (scaled to 55%).
- Shares per 1k views (25%, saturating at 25/1k).
- Follows per 1k views (20%, saturating at 15/1k) — directly measures audience conversion.
- Saves per 1k views (15%, saturating at 30/1k).
- Missing metrics (e.g., no follower count in export) are **never treated as zero**; weights renormalize over available signals.

### 4. Example Topic Assessments (Real Runs)

**A. Psychology — verified with Steel (2007) + Frontiers in Psychology:**
```json
{
  "topic": "Why do we procrastinate on things that matter?",
  "content_pillar": "psychology_discipline",
  "suggested_hook": "Why does your brain avoid hard tasks even when you care?",
  "hook_type": "personal_stakes",
  "curiosity_potential": 7.25,
  "audience_relevance": 8.05,
  "audience_score": 6.65,
  "evidence_score": 7.1,
  "confidence": 0.7,
  "trend_relevance": null,
  "evidence_gap": false,
  "recommended_duration_seconds": 45,
  "risks": [
    "No limitations recorded; avoid presenting early findings as settled fact.",
    "Avoid pop-neuroscience myths (e.g. 'you only use 10% of your brain'...)."
  ],
  "is_virality_prediction": false
}
```
Before research (`brief=None`), the same topic scores `evidence_score=2.0` and `evidence_gap=True` — proving audience appeal cannot masquerade as verified evidence.

**B. Science — discovery-selected topic (`--discover --auto --pillar science_discoveries`):**
- Topic: *"Why gravitational time dilation is real"* → 6 ReAct calls, sources `https://doi.org/10.12942/lrr-2003-1` (*Living Reviews in Relativity*) + `10.37082/ijirmps.v14.i5.233232`.
- Hook: *"Why gravitational time dilation is real?"* (`curiosity_question`), `audience_score=6.39`, `evidence_score=5.0`, `approved=True` (`fact=10.0`).

### 5. Example Generated Scripts (Retention Format)

**Psychology (45s auto-recommended, 104 words, `fact=10.0`, `script=9.06`):**
1. **Hook (0–3s):** *"Why does your brain avoid hard tasks even when you care?"*
2. **Core idea:** *"Psychologists who study motivation found: neuroticism, rebelliousness, and sensation seeking show only a weak connection."* + *"Think of an unpleasant task like a loud alarm: delaying it brings quick relief."*
3. **Metaphor / pattern shift:** *"Think of it like a smoke alarm overreacting to toast: your brain treats discomfort as danger and runs."*
4. **Concrete mechanism:** *"In practice, strong and consistent predictors of procrastination were task aversiveness, task delay, self-efficacy."*
5. **Payoff + CTA:** *"Make the first step tiny and immediate: shrink the task until starting feels easier than avoiding it. Follow to understand your mind better."*

**Duration matrix verified (both psychology and multimodal AI topics):**

| Target | Psychology words | AI words | Fact score | Script score | Approved |
|---|---|---|---|---|---|
| 20s | 51 | 43 | 10.0 | 9.06 | Yes |
| 30s | 72 | 72 | 10.0 | 9.06 | Yes |
| 45s | 104 | 88 | 10.0 | 9.06 | Yes |
| 60s | 121 | 117 | 10.0 | 9.06 | Yes |

All 10 non-arXiv evergreen topics across psychology and science also passed the Quality Gate at `fact=10.0/10`.

### 6. Performance Analytics Schema

`VideoPerformance` tracks: `video_id`, `run_id`, `title`, `topic`, `published_at`, `views`, `average_watch_time_seconds`, `completion_rate` (0–1), `likes`, `shares`, `saves`, `comments`, `profile_visits`, `new_followers`, `traffic_source` (dict), `duration_seconds`, `content_pillar`, `hook_type`, `experiment_id`, `variant_id`.

Computed normalized properties: `shares_per_1k`, `saves_per_1k`, `follows_per_1k`, `comments_per_1k`, `watch_ratio`.

**Manual import (no TikTok API key required):**
- CLI: `python -m app.cli --import-analytics export.csv --performance-report`
- API: `POST /api/v1/analytics/import` with `{"path": "export.csv"}`.
- Accepts TikTok Studio CSV/JSON headers (`Video ID`, `Video title`, `Video views`, `Average watch time` as `MM:SS` or seconds, `Watched full video` as `54%` or `0.54`, `Total shares`, `Total favorites`, `New followers`, `Traffic source`, etc.).
- Automatically links rows to `output/*/orchestrator_result.json` (by `run_id` or title/hook similarity ≥ 0.72) to backfill pillar, hook type, topic, and duration. Stores deduplicated records in `output/performance/videos.jsonl`.

### 7. Feedback Loop & Controlled Experiments

- **Minimum sample guard:** with `< 5` imported videos (`min_sample_size=5`), `sufficient_data=False` and the system keeps the initial 40/35/25 testing mix — it never overreacts to 1–2 videos.
- **Bucket reliability:** each pillar/hook/duration bucket needs `≥ 3` videos before driving changes.
- **Outlier resistance:** bucket scores use **Bayesian shrinkage** toward the global median (`prior_strength=3.0`) on `video_growth_index` (retention + shares + saves + follows), so one viral outlier cannot hijack strategy.
- **Bounded weight updates:** pillar weights blend 70% editorial target + 30% shrunk growth share, capped at **±10 percentage points** from baseline (floor 0.15). Underperforming topics (`< 0.75 × median`) and top follower-converting topics are surfaced in `PerformanceInsights`.
- **Feedback into creation:** `feedback_context()` passes `pillar_weights` and `hook_prior` into `TopicDiscovery` ranking on every `--auto` run (disable with `--no-feedback`).
- **Controlled experiments** (`ContentExperiment`):
  - Types: `same_topic_different_hooks`, `same_hook_different_storytelling`, `different_durations`, `different_pillars`.
  - Variants carry the controlled variable (`hook_type`, `storytelling_style`, `duration_seconds`, `content_pillar`) and attached `video_ids`.
  - `evaluate_experiment` returns `inconclusive` until every variant reaches `min_views_per_variant` (default 500); then declares a winner by mean `growth_index` and records the margin.

### 8. Test & End-to-End Verification Results

- **Unit tests:** `.venv/bin/python -m unittest discover -s tests -v` → **29/29 OK** (~14s):
  - 12 pre-existing tests (6 visual-prompt + 6 Evidence Graph) — unchanged and passing.
  - 17 new tests (7 audience intelligence + 5 topic discovery/retention + 5 performance/experiments).
- **Full illustrated CLI run:**
  - Command: `.venv/bin/python -m app.cli "Why do we procrastinate on things that matter?" --auto --seed 77`
  - Output: `output/20261212-233041-pipeline-why-do-we-procrastinate-on-things-/`
  - 6 ReAct calls (`final_answer`), 2 peer-reviewed DOI sources, confidence **0.95**, auto-selected **45s** duration.
  - Quality: `approved=True` (`fact=10.0`, `originality=9.5`, `script=9.06`), `publish_status=pending_human_approval`.
  - Media: `tiktok_lesson.png` (1080×1920, visually inspected: full-bleed anime Sensei, editorial hook, non-academic framing) + 5 illustrated scenes + `final.mp4`.
- **Discovery-to-quality CLI run:**
  - Command: `.venv/bin/python -m app.cli --discover --auto --no-media --pillar science_discoveries`
  - Selected *"Why gravitational time dilation is real"* → `approved=True` (`fact=10.0`, `script=9.06`), `pending_human_approval`.
- **Duplicate gate:** re-running the same procrastination task via API returned `approved=False` (`originality=4.0`, `duplicate_of=20261212-233041-...`) while keeping `fact=10.0`.
- **Live FastAPI checks:** `/health`, `/api/v1/topics/discover`, `/api/v1/audience/assess` (`run_research=true`), `/api/v1/performance/insights`, `/api/v1/experiments`, and `/api/v1/agents/run` all returned HTTP 200. (Test-only experiment/duplicate artifacts were removed from `output/` afterward.)
- **CLI analytics import:** `--import-analytics` + `--performance-report` imported a 2-row TikTok CSV export and correctly held `sufficient_data=False` (2/5 videos).

### 9. Remaining Limitations

- **Audience scores are still hypotheses until real data arrives:** offline rubric scores use transparent lexical/structural signals; without `OPENAI_API_KEY`, there is no semantic LLM audience judge yet.
- **No official TikTok API integration:** analytics rely on manual CSV/JSON exports from TikTok Studio; comment sentiment and traffic-source trends are stored but not yet deeply mined.
- **Keyless scholarly coverage:** OpenAlex lacks abstracts for some older papers; Crossref is available as a backup metadata source but is not yet queried automatically when OpenAlex lacks an abstract. RSS feeds depend on external availability.
- **Offline TTS:** without `OPENAI_API_KEY` or ElevenLabs keys, videos still use an ambient pad instead of spoken voiceover, which limits real-world retention benchmarking.
- **Experiment statistics:** experiments compare mean growth index above a view threshold; they do not yet compute confidence intervals or sequential-testing corrections.

### 10. Recommended Next Milestone

**Milestone 3.1 — Closed-Loop Publishing & Real Retention Learning:**
1. Add `OPENAI_API_KEY` (or ElevenLabs) for spoken narration and semantic LLM audience assessment.
2. Connect the official **TikTok Content Posting API** behind the existing human-approval gate, plus scheduled TikTok Analytics API pulls (falling back to CSV import).
3. Run the first 12-video controlled launch matrix (3 pillars × 2 hook types × 2 durations: 20s/30s) so each bucket crosses the `min_bucket_size=3` reliability threshold, then let the feedback loop adjust pillar weights and hook priors from real viewer retention.

### Run Log — Full Discovery-to-Video Execution (`--discover --auto --seed 101`)

- **Unit tests:** 29/29 OK before and after AI hook-grammar regression assertions.
- **Hook fixes during run:** `_make_hook` no longer wraps existing direct questions in `"Why does ... matter?"`, no longer strips the `"A"` from `"AI"` (`"I models"`), strips trailing conjunctions after word-budget trimming, and generates natural RAG/memory questions (`"How can AI answer from your private documents?"`, `"Why does AI forget your earlier instructions?"`).
- **Performance report (`--performance-report`):** 0 analytics imported → `sufficient_data=False`, baseline 40/35/25 weights held.
- **Autonomous topic selection:** discovery ranked *"How long does it really take to build a habit?"* #1 (`audience_score=7.55/10`, `evidence_score=5.0/10`, `evidence_gap=True`).
- **Research & Evidence Graph:** 6 ReAct calls (`final_answer`), 2 peer-reviewed DOI sources (Lally et al. 2010 *European Journal of Social Psychology* + related habit study), 2 verbatim claims, 5/5 script statements supported (`unsupported_rate=0.0`, `fact=10.0`).
- **Evidence-gap guard verified live:** because Lally's abstract reported no limitations, `evidence_score=5.0 < 6.0` triggered `evidence_gap=True` and logged `WARNING evidence_gap: audience potential (7.55/10) outpaces verified evidence (5.0/10); claims remain strictly limited to verified sources.` without fabricating certainty or blocking verified claims.
- **Script & Quality:** 30s retention script (`personal_stakes` hook: *"Why willpower fails where tiny habits win."*), approved on first draft (`originality=9.5`, `script=9.06`).
- **Output folder:** `output/20261212-234921-pipeline-how-long-does-it-really-take-to-bu/` — `tiktok_lesson.png` (9/9 visual checks passed, visually inspected) + 4 illustrated scenes + `final.mp4` (31.6s, 1080×1920 H.264, 24 fps, AAC audio; frame at 14s visually inspected). Provider: `mixed:pollinations:flux,procedural:cinematic_fallback` (one scene hit free-tier throttling and used the cinematic fallback); TTS: `offline_ambient`; `publish_status=pending_human_approval`.

---

## 13. AgentOs 3.1 — Phase 0 Repository Audit & Architecture Specification

**Status:** Phase 0 complete. Full architecture documented in **`ARCHITECTURE.md`**. No pipeline code rewritten before audit.

### Scope Inspected
- Custom ReAct engine (`app/agent/react/`: engine, state, registry, executor, observation, stop, context).
- Four agents (`research_agent.py`, `script_agent.py`, `quality_agent.py`, `production_agent.py`).
- Evidence Graph, Audience Intelligence, Topic Discovery, Performance Intelligence, creative persona/prompts (`educator_persona.py`, `prompt_utils.py`, `art_director.py`).
- Rendering & audio (`renderer.py`, `poster_renderer.py`, `tts.py`, `image_generator.py`, `verifier.py`).
- FastAPI routes, CLI flags, output persistence layout, and all 29 unit tests.

### Real Baseline Measurements (Existing `final.mp4` Files)
| Metric | Habit Run (`20261212-234921`) | Procrastination Run (`20261212-233041`) |
|---|---|---|
| Resolution / FPS / Codec | 1080×1920, 24 fps, H.264 High | 1080×1920, 24 fps, H.264 High |
| Duration | 31.60s (4 beats) | 47.90s (5 beats) |
| Audio | AAC mono 24 kHz, mean `-25.2 dB`, peak `-19.1 dB` | AAC mono 24 kHz, mean `-25.1 dB`, peak `-19.1 dB` |
| Spoken narration | None (`offline_ambient` sine pad) | None (`offline_ambient` sine pad) |
| FFmpeg `blackdetect` / `freezedetect` / `scene>0.20` | 0 / 0 / 0 events | 0 / 0 / 0 events |
| Pillow center-ROI 1s frame diff | **`0.0` for 4–5s stretches** (8–12s, 18–22s, 27–29s) | **`0.0` for up to 7s stretches** (29–35s, 41–47s) |

### Key Audit Findings
1. **`zoompan` saturation freezes long beats:** `min(1.0+0.0007*on, 1.08)` hits its zoom cap at ~4.8s, leaving up to 7s of pixel-identical static frames at the end of longer beats. Pixel-noise `freezedetect` alone misses this; center-ROI frame-difference plateau detection is required.
2. **Fade-through-black transitions:** every beat applies 0.25s fade-in + 0.25s fade-out to black, creating repeated luminance dips between scenes.
3. **Missing voiceover offline:** `offline_ambient` produces a stationary 55/110/164.81 Hz pad with no speech.
4. **Static per-beat captions:** one overlay PNG per beat; no phrase-level caption timing.
5. **Reusable 3.1 foundations:** `ReActEngine` + `StopController` (revision loop), `EvidenceGraph` (factual regression veto), `QualityVerifier` (safe-zone checks), `PerformanceIntelligence` (sole source of real audience metrics), and existing 7 dependencies (`imageio-ffmpeg` + `Pillow` + stdlib) are sufficient — **zero new dependencies required**.

### Proposed 3.1 Subsystem (`app/agent/creative/`)
`models.py`, `policy.py`, `backends.py`, `video_analyzer.py`, `critic.py`, `improvement_planner.py`, `revision_controller.py`, `asset_graph.py`, `version_evaluator.py`, `creative_memory.py`, `engine.py` — with content-addressed selective regeneration, immutable `versions/v<n>/` outputs, three-tier memory (internal AI evaluation vs human feedback vs real audience performance), and configurable `CreativeQualityPolicy` (`APPROVED` / `NEEDS_REVISION` / `HUMAN_REVIEW_REQUIRED`) keeping `pending_human_approval` mandatory.

### Verification
- `.venv/bin/python -m unittest discover -s tests` → **29/29 OK** (historical Phase 0 baseline; see Section 14 for current suite).

---

## 14. AgentOs 3.1 — Evaluation Engine Phase 1 & Comprehensive Audit (December 14, 2026)

### Implemented in Phase 1 (`app/agent/creative/`)
- `contracts.py` (`schema_version="3.1.0"`): explicit `EvidenceObservation` (measured/extracted fact), `EvaluationInterpretation` (meaning), and `ImprovementHypothesis` (proposed fix); `EvaluationContext`, `EvaluationCriterion`, `EvaluationFinding`, `EvaluationReport`, `CriticalFailure`, `EvaluationDisagreement`, `ImprovementTask`/`ImprovementPlan` with `VerificationCriterion`, `HumanReview`, `EvaluationBenchmarkItem`, and reliability records. Validators reject inverted/out-of-video timestamps, dangling observation IDs, non-finite values, out-of-range scores/confidences, and AI assertions masquerading as deterministic measurements.
- `rubric.py`: 12 required dimensions with 5-band behavioral anchors and 4 content profiles (`psychology_discipline`, `ai_technology_future`, `science_discoveries`, `general_story`). Creative and factual scores are computed separately.
- `gates.py`: 7 explicit `EvaluationDecisionState`s. Deterministic technical failures and EvidenceGraph-verified factual failures auto-block (`blocked_by_quality_gate`); unverified AI assertions request evidence (`needs_more_evidence`); creative criticisms route to `improvement_required`; unresolved major disagreements escalate to `pending_human_approval`. Passing internal gates still requires `pending_human_approval`.
- `reliability.py` (`EvaluatorReliabilityMonitor`): repeated-run consistency, human–AI agreement, FP/FN, critical-failure recall, pairwise agreement, calibration bins, cost/latency. Reports `uncalibrated_no_human_labels` until completed `HumanReview` records exist.
- Re-exported lazily from `app/schemas.py`.

### Confirmed Bugs Fixed During Audit
1. **`RevisionController` (`revision_controller.py`):**
   - `RevisionPolicy` retried terminal `rejected_by_quality_gate` edits until `StopController` aborted → now records `failed_actions`, skips dependents, and stops cleanly.
   - `_tool_revise_script` rolled back valid single-beat edits because of untouched beats → now validates revised beats directly against `EvidenceGraph` before committing.
   - Re-running `improve()` deleted existing `versions/v<n>/` via `shutil.rmtree` → now allocates fresh version numbers and resumes from the best accepted version.
   - Motion-only/prompt-only revisions omitted `lesson.json` → `_tool_render` now always writes `lesson.json` and copies `research_brief.json` / `audience_assessment.json`, and preserves `--no-illustrations` base runs.
   - ReAct `analyze_video`/`evaluate_creative_quality` accepted arbitrary filesystem paths → now confined to the run/output directories.
   - ReAct loop received research-only arXiv/OpenAlex instructions → now uses `REVISION_REACT_SYSTEM_TEMPLATE` via optional `system_template` on `ReActEngine`/`ContextBuilder`.
2. **`AssetGraph` (`asset_graph.py`):** unrendered segments lacked fallback input hashes; missing per-beat `scene_{i}.wav` files fell back to the full `voiceover.wav` (multiplying duration by beat count). Both fixed.
3. **`ImprovementPlanner` (`improvement_planner.py`):** non-hook script/caption edits no longer force unnecessary scene-image regeneration unless a visual/metaphor mismatch is flagged.
4. **`CreativePolicy` (`policy.py`, `models.py`):** added missing `retention_structure` floor so frozen videos route to `NEEDS_REVISION`.
5. **`VersionEvaluator` (`version_evaluator.py`):** accepts regression-free improvements as `best_version` (`accepted_improvement_pending_human_review`) while keeping human review mandatory.
6. **`PerformanceIntelligence` (`performance_intelligence.py`):** non-atomic writes and silent reset-to-empty on corrupt JSON/JSONL caused silent data loss of experiments/analytics → now uses atomic temp-file + `os.replace` and raises `ValueError` on corruption rather than overwriting.
7. **`ResearchAgent` / `reference_sources.py`:** transient `fetch_paper`/`fetch_reference` failure after a successful search crashed brief synthesis → now falls back to the retrieved search abstract (with accurate `sources_verified` counts).
8. **`OpenAIVisionBackend` (`backends.py`):** hallucinated VLM timestamps are dropped, matched frames snap to submitted keyframe timestamps/scene indices, and out-of-range scores are clamped instead of crashing the batch.
9. **`EvaluatorReliabilityMonitor` (`reliability.py`):** critical FP/FN/recall now use human-confirmed codes only (never AI-authored benchmark expectations), and repeated-run consistency is grouped per evaluator/model/rubric version.

### Verification
- `.venv/bin/python -m unittest discover -s tests -v` → **111/111 OK** (29 original core + 28 creative + 45 Phase 1 + 9 audit regression tests).
- Real-media checks: `output/20261212-234921-.../final.mp4` (4 scenes, ambient pad only, frozen tails) and `output/20261212-233041-.../final.mp4` (5 scenes, 22.5s frozen tails, `overall=6.65`, `NEEDS_REVISION`).
- FastAPI offline checks: `/health` (200), `/api/v1/audience/assess` (200), `/api/v1/analytics/import` (404 missing, 400 bad extension), `/api/v1/experiments/{id}/evaluate` (404 unknown).
- Remaining incomplete items (as of Section 14 audit; ASR + CLI evaluation addressed in Section 15): post-render `VerificationCriterion` auto-check pending; `IndependentAIAuditor`, `EvaluationAggregator`, `EvaluationMemory`, benchmark dataset, and API/orchestrator wiring not yet implemented. FastAPI has no authentication (localhost use only).

---

## 15. AgentOs 3.1 — Phase 2: Runnable Evidence-Based Video Evaluation Engine (December 14, 2026)

### Objective achieved

Connected the Phase 1 contracts into a working offline execution path on real MP4 files:

```text
EvaluationContextBuilder → VideoAnalyzer (frames, scenes, frozen ROI, blanks, repeats, audio, ASR, captions, optional VLM)
  → EvidenceObservation records → 12-dimension EvaluationReport → evaluate_gate → CLI output + atomic JSON report
```

### Changed / added files

- **Added:** `app/agent/creative/context_builder.py` (`EvaluationContextBuilder`), `app/agent/creative/evidence.py` (`build_evidence_observations`), `app/agent/creative/evaluator.py` (`EvaluationEngine`), `tests/test_evaluation_engine.py` (16 tests).
- **Extended:** `app/agent/creative/contracts.py` (`FindingState`, `EvaluationFinding.limitations`, `EvaluationContext` media/scene/caption/missing-info fields, `EvaluationReport.capabilities_unavailable`), `app/agent/creative/models.py` (`TranscriptSegment`, `TranscriptResult`, `CaptionCheck`), `app/agent/creative/video_analyzer.py` (real ASR invocation with timestamp validation, caption reading-speed/safe-zone/timing checks, invalid-stream guard), `app/agent/creative/gates.py` (validated creative defects surface as `improvement_required` before optional-evidence gaps, while clean incomplete runs stay `needs_more_evidence`), `app/agent/creative/rubric.py` (semantic required observation kinds), `app/agent/creative/critic.py` (substantive closing takeaways no longer misclassified as CTA-only), `app/agent/creative/__init__.py`, `app/cli.py` (`--evaluate-video`, `--report-out`, `--evaluation-profile`, `--require-narration`, exit codes `0–4`).
- **Documentation:** `docs/agents/*.md` (all agents + index), `docs/API_DESIGN.md`, `ARCHITECTURE.md` §0, `.env.example`.

### Architecture decisions

1. **Extend, don't replace:** `EvaluationEngine` reuses `VideoAnalyzer` and `CreativeCritic` heuristic signals, mapping them into the 12 approved dimensions and attaching exact `EvidenceObservation` IDs by scene/time/kind.
2. **Explicit per-dimension state:** `evaluated`, `insufficient_evidence`, `not_evaluated`, `evaluation_error`. Without VLM/LLM, `visual_relevance` and `emotional_engagement` abstain (`score=None`) rather than receiving arbitrary heuristic scores; without speech/ASR, `narration_quality` abstains; without captions metadata, `caption_quality` abstains; without `EvidenceGraph`/`ResearchBrief`, `factual_reliability` abstains.
3. **Honest caption consistency:** verbatim token overlap is measured, but paraphrased editorial captions are **not** flagged as major mismatches on low word overlap alone. Deterministic caption weaknesses are limited to >12 words, reading speed >20 chars/s (or >200 wpm), safe-zone violations on rendered glyph bounds, dead speech windows, and cross-scene timing drift. Full script-vs-transcript token F1 detects off-script voiceovers.
4. **Read-only input handling:** CLI evaluation writes analysis keyframes to a temporary directory and saves reports atomically to `output/evaluations/` (or `--report-out`), never mutating the source video directory.
5. **Reproducibility:** saved JSON validates back into `EvaluationReport`; calling `evaluate_gate(restored)` reproduces the identical `GateDecision`.

### Representative video results (saved under `output/evaluations/phase2_samples/`)

| Example | Mode | Creative / Factual / Technical | Gate decision (exit) | What was detected / not detected |
|---|---|---|---|---|
| **1. Good-quality synthetic** (`01_good`) | Offline CLI | `8.78 / None / 10.0` | `needs_more_evidence` (`2`) | Distinct moving scenes, clean audio signal, safe captions (9.5). Abstained on `visual_relevance`, `emotional_engagement`, `narration_quality` (no VLM/ASR) and `factual_reliability` until brief added. |
| **1b. Good-quality + brief** | Python + mock ASR & VLM | `8.67 / 10.0 / 10.0` | `evaluation_passed` (`0`, still `pending_human_approval`) | All 12 dimensions evaluated (creative dims 7.2–9.2); ASR verified spoken script; VLM confirmed scene relevance (8.0–9.0). |
| **2. Frozen/repetitive real AgentOS run** (`20261212-234921` habit video) | Offline CLI | `7.35 / 10.0 / 8.02` | `improvement_required` (`1`) | Caught real defects missed pre-render: **12.5s of frozen tails** (4.0s, 5.0s, 3.5s → `pacing=3.08`), **scene 3 near-identical to scene 0** (similarity `0.990` → `visual_variety=4.73`), ambient pad only (`audio_quality=5.0`). Caption glyphs verified inside safe zone (`9.5`). |
| **3. Narration/visual mismatch synthetic** (`03_mismatch`) | Offline CLI | `8.78 / None / 10.0` | `needs_more_evidence` (`2`) | **Cannot detect semantic visual mismatch offline**; `visual_relevance` and `narration_quality` abstain honestly. |
| **3b. Mismatch + off-script speech & unrelated visuals** | Python + mock ASR & VLM | `7.01 / None / 10.0` | `improvement_required` (`1`) | `visual_relevance=1.50` (VLM relevance 1.0–2.0), `narration_quality=5.70` (spoken transcript diverged from script, token F1=`0.04`). Paraphrased captions not falsely penalized (`caption_quality=9.5` with explicit limitation). |

### Tests & known limitations

- New Phase 2 tests: **16** in `tests/test_evaluation_engine.py` (valid/invalid/missing/remote MP4, missing & successful ASR, invalid ASR timestamps, missing captions, reading speed, timing drift, paraphrase handling, frozen/repeated scenes, insufficient evidence, black-opening & EvidenceGraph blocking, semantic mismatch offline vs. VLM, serialization round-trip, CLI subprocess exit codes).
- Full suite result: see completion summary below (127 tests).
- **Known limitations:** no pixel OCR for external burned-in captions; speech presence uses a deterministic band/modulation heuristic; ASR/VLM require an OpenAI-compatible endpoint (none configured by default); prosody/voice naturalness and viewer emotion are not scored offline; independent auditor, autonomous revision verification, creative memory, benchmark calibration, and FastAPI evaluation routes remain unimplemented.

---

## 16. AgentOS Control Center — Operational Browser Interface (December 14, 2026)

### Objective achieved

Built a complete, authenticated browser-based operational command center for AgentOS, served directly by FastAPI and launched with a single command:

```bash
.venv/bin/python -m app.cli --control-center
```

- **Web UI:** `http://127.0.0.1:8000` (React 18 + TypeScript + Vite SPA in `frontend/`, compiled to `frontend/dist/` and served by FastAPI; opens the default browser after `/health` passes).
- **Architecture & setup docs:** `docs/control-center/ARCHITECTURE.md`, `docs/control-center/SETUP.md`, `docs/control-center/ENGINEERING_REPORT.md`, and `docs/API_DESIGN.md` §6.

### What was added

- **Backend (`app/control_center/`, `app/api/control_center.py`):** Pydantic v2 contracts, Bearer token auth (`output/.control_center_token`, `0600`), recursive secret redaction, path-confined artifact streaming, rate limiting, SQLite WAL control-plane store (`output/control_center.db`: runs, ordered events, approvals, evaluations, logs, index metadata), read-only historical artifact indexer, background `RunService` with cooperative cancellation, fetch-stream SSE with `Last-Event-ID` replay and heartbeat-safe queues, `EvaluationService`, `ApprovalService` (writes `approval.json`), `AgentRegistry` (live tool schemas + stats), and `SystemService`.
- **Core hooks (backward-compatible, default `None`):** `ReActEngine`, `ResearchAgent.run`, and `ContentOrchestrator.run` accept optional `on_event` and `cancel_check` callbacks; `ContentOrchestrator.run` accepts a pre-allocated `run_id`.
- **Legacy API hardening:** all `/api/v1/*` routes require Bearer auth; `/analytics/import` confined to `output/` and `imports/` (plus bounded `POST /analytics/upload`); `/lessons/character` defaults `force=false`.
- **Frontend (`frontend/src/`):** dark-first charcoal/graphite design system with violet accents; all 12 navigation modules (Command Center, Agents, Runs + live Run Inspector, Creative Studio with side-by-side version comparison, Evaluation Center with 12-dimension states and timestamp-to-video seeking, Improvement Center, Approvals with mandatory confirmation, Research & Evidence with interactive SVG EvidenceGraph, Audience Intelligence, System Administration) plus explicit **Unavailable** pages for the unimplemented Independent AI Auditor and Creative Memory.

### Verification

- **Backend Control Center tests:** `tests/test_control_center.py` — **19/19 OK** (auth, redaction, path traversal, indexing, filtering, SSE replay + heartbeat survival, cooperative cancellation, approval confirmation & DB-rebuild durability, legacy import confinement, async launcher, restart recovery).
- **Frontend tests:** `frontend/src/test/app.test.tsx` — **13/13 OK** (Vitest + Testing Library); production build `npm run build` passes with zero warnings.
- **Live HTTP end-to-end:** indexed 24 real runs in 0.86s warm / 3.5s cold; executed real pipeline runs over HTTP while consuming **34 live SSE events**; verified rendered 1080×1920 MP4 streaming, 12-dimension evaluation reports (including EvidenceGraph auto-blocking an unverified numeric claim and frozen-tail weaknesses), and human approval decisions updating run state and ordered history.
