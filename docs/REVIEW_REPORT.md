# AgentOS — Review Report (Claude provider + efficiency pass)

**Date:** 2026-12-16 · **Scope:** full project re-check, Claude LLM provider, performance work, end-to-end run on Windows 11.

**Result:** 154/154 Python tests pass (before: 145 pass, 1 fail). Frontend: 13/13 tests pass, production build clean. CLI pipeline and Control Center (`http://127.0.0.1:8000`) both run.

---

## 1. What changed

### 1.1 Claude as an LLM provider
| File | Change |
|---|---|
| `app/agent/llm.py` | Rewritten as a provider-agnostic client. `complete_json()` keeps the same contract (validate → one repair retry) for both providers, so no agent changed. **Claude** uses the official `anthropic` async SDK: pooled connections, SDK retries on 408/409/429/5xx, cached system prompt (`cache_control`), `output_config.effort`, refusal handling, and JSON extraction that tolerates code fences. **OpenAI-compatible** path kept, now with a pooled client and bounded retries. |
| `app/config.py` | New settings: `LLM_PROVIDER` (auto/anthropic/openai/offline), `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` (default `claude-opus-5-5`), `ANTHROPIC_EFFORT`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, `OPENALEX_API_KEY`, `IMAGE_CONCURRENCY`. New properties `active_llm_provider` / `active_llm_model`. |
| `app/main.py` | Closes pooled LLM clients on shutdown. |
| `app/control_center/agent_registry.py`, `system_service.py` | Report Claude as a provider; "LLM available" now means *any* configured LLM, not only an OpenAI key. |
| `app/agent/creative/improvement_planner.py` | LLM cost estimate keyed on the active provider. |
| `requirements.txt`, `.env.example` | Added `anthropic==2.22.0` and documented the new variables. |

**Provider resolution (`LLM_PROVIDER=auto`):** Claude if `ANTHROPIC_API_KEY` is set → else OpenAI if `OPENAI_API_KEY` is set → else offline deterministic mode.

Claude never receives `temperature`, because current Claude models reject sampling parameters. Speed versus depth is controlled with `ANTHROPIC_EFFORT` instead (`low` is fastest and cheapest).

### 1.2 Efficiency
| Area | Before | After |
|---|---|---|
| Remote TTS (OpenAI / ElevenLabs) | One scene at a time | Up to 4 scenes concurrently; ffmpeg normalization moved off the event loop; scene order preserved |
| TTS vs. images | TTS started only after all images were done | TTS starts first and overlaps poster + scene image generation |
| Offline TTS | CPU loop blocked the event loop | Runs in a worker thread, so it truly overlaps image I/O |
| Scene images | Strictly sequential | Bounded parallelism via `IMAGE_CONCURRENCY` (default 1; see §3.5) |
| LLM calls | New TCP+TLS connection per call, no retries | Pooled client per event loop, automatic retries |
| Research | Pinned-DOI lookup, *then* related search | Both run concurrently |
| OpenAlex rate limits | Instant crash | Short backoff honoring `Retry-After`; fails fast when the wait is hours |

**Measured:** production (poster + 5 scenes + voice + MP4) takes **12 s** with `IMAGE_PROVIDER=procedural`, versus **5 min 17 s** with anonymous Pollinations. The difference is the external image provider, not the code; see §3.5.

### 1.3 Bug fixes
1. `search_references` crashed when the pinned-DOI lookup failed, discarding valid related results. It now degrades gracefully.
2. The test `test_openalex_fetch_failure_falls_back_to_search_abstract` patched the wrong module and was making live network calls. Fixed.
3. A research failure with no verified source now raises a clear, actionable error instead of a bare `ValueError`.

### 1.4 New tests / safety
- `tests/test_llm_providers.py` (8 tests): provider resolution, the Claude request shape (no temperature, effort set, cached system prompt), the repair retry, refusal handling, offline mode, and concurrent TTS ordering. Claude is mocked, so no API cost.
- `tests/conftest.py`: forces the test suite offline even if a real `ANTHROPIC_API_KEY` exists in `.env` or the environment.

---

## 2. Current architecture

```text
 Interfaces:  CLI (app/cli.py)   |   FastAPI /api/v1 (app/api/routes.py)   |   Control Center API + React UI (app/api/control_center.py, frontend/)
                                              │
                          ContentOrchestrator (app/services/orchestrator.py)
                                              │
   TopicDiscovery ──► ResearchAgent (ReAct) ──► AudienceIntelligence ──► ScriptAgent ──► QualityAgent ──► ProductionAgent
   (OpenAlex/arXiv/RSS)  tools: arXiv | OpenAlex      6 audience dims         ≤3 drafts      EvidenceGraph     poster, scenes,
                         → ResearchBrief +                                                  + dedupe +        TTS ║ images (parallel),
                           EvidenceGraph                                                    critic gate       FFmpeg MP4
                                              │
                    ┌─────────────────────────┴──────────────────────────┐
                    │  LLMClient (app/agent/llm.py) — one chokepoint      │
                    │   ├─ anthropic → Claude (official SDK)             │
                    │   ├─ openai    → /chat/completions (httpx pool)    │
                    │   └─ offline   → deterministic policies            │
                    └────────────────────────────────────────────────────┘
   Media providers:  images = OpenAI | Pollinations | procedural      TTS = ElevenLabs | OpenAI | offline ambient
   Creative engine (app/agent/creative/): VideoAnalyzer → EvaluationEngine/Critic → ImprovementPlanner → RevisionController → VersionEvaluator
   Control Center (app/control_center/): run registry (SQLite), approvals, auth token, rate limiting, event log, indexer
   Persistence: output/<run_id>/… (JSON artifacts, frames, wav, mp4) + output/*.jsonl metrics
```

Key properties:
- **Every agent works without keys.** An LLM key upgrades decisions and writing; it is never required.
- **Evidence first.** Scripts are checked claim by claim against the EvidenceGraph, and research fails rather than invent sources.
- **Human in the loop.** Successful runs end at `pending_human_approval`; nothing auto-publishes.

Full detail: `ARCHITECTURE.md`, `docs/control-center/ARCHITECTURE.md`, `docs/agents/*.md`.

---

## 3. Every failure seen: why, and how to fix it

### 3.1 Failing unit test — FIXED
- **What:** `test_openalex_fetch_failure_falls_back_to_search_abstract` failed.
- **Why:** two bugs. (a) `research_agent.py` imports `query_openalex` by name, so patching `reference_sources.query_openalex` had no effect and the test made real HTTP calls. (b) When the pinned-DOI lookup raised, `search_references` crashed instead of falling back to the related results.
- **Fix applied:** patch at the import site, and make the pinned lookup non-fatal (it now also runs concurrently).

### 3.2 `.venv` unusable on Windows — WORKED AROUND
- **What:** `.venv` has `bin/` and `lib64/` with Python 3.14 for Linux; there is no `Scripts/python.exe`.
- **Why:** the venv was created on Linux or WSL. Virtual environments are not portable across operating systems.
- **Fix:** I created `.venv-win` (git-ignored). To recreate it yourself:
  `py -3.15 -m venv .venv-win && .venv-win\Scripts\pip install -r requirements.txt pytest`

### 3.3 Frontend tools missing (`'vitest' is not recognized`) — FIXED
- **Why:** `frontend/node_modules` was also installed on Linux, so the Windows binaries were absent.
- **Fix:** `cd frontend && npm ci` (already done). Rerun it whenever you switch operating systems.

### 3.4 Research crashes: `Cannot build reference ResearchBrief without a verified reference` — NEEDS YOUR ACTION
- **What:** non-AI topics (psychology, science, …) failed in research.
- **Why:** OpenAlex returned **429 Too Many Requests**. It now meters unauthenticated traffic with a small free *daily budget shared per IP address*, and this network's budget was used up (`Retry-After` ≈ 4 hours). AI topics still work because they route to arXiv.
- **Fix applied:** bounded retry, fail fast on long waits, and a clear error message naming the cause.
- **Your fix:** get a free key at <https://help.openalex.org/api/authentication/> and set `OPENALEX_API_KEY=` in `.env`; it is sent as a Bearer token. Otherwise, wait for the daily reset.

### 3.5 Full video takes ~5 minutes; some images fall back to procedural — PROVIDER LIMIT
- **What:** in one run, scene images took about 3 min 46 s, the poster took 67 s, and 2 of 6 images fell back to procedural art.
- **Why:** anonymous Pollinations allows **one concurrent request per IP**; a second parallel request gets `402` immediately. Each 1080×1920 image takes 35–48 s in their queue, and occasional failures burn the full time budget before falling back. Running requests in parallel cannot help on this tier.
- **Your fix (choose one):**
  - Fast and free: `IMAGE_PROVIDER=procedural` (about 12 s for production; simpler visuals).
  - Best quality: set `OPENAI_API_KEY` with `IMAGE_PROVIDER=openai` and `IMAGE_CONCURRENCY=3` or `4`. Scenes then render in parallel.
  - Keep Pollinations but fail sooner: lower `IMAGE_TOTAL_BUDGET_SECONDS` (for example 45).

### 3.6 Quality gate: `blocked_by_quality_gate` / "Topic/hook is too similar" — EXPECTED BEHAVIOUR
- **Why:** with no LLM key, the deterministic script writer reuses a small set of hooks (for example "Why do AI agents still fail at complex tasks?"). The originality check compares against every earlier run in `output/` and correctly blocks near-duplicates.
- **Your fix:** set `ANTHROPIC_API_KEY`; Claude writes topic-specific hooks. For testing only, use clearly different topics or clear old runs from `output/`.

### 3.7 Offline lesson writer picks the wrong topic (vaccines → "Fine-Tuning") — EXPECTED WITHOUT LLM
- **Why:** offline `EducatorAgent` matches the request against a fixed persona catalog, and unknown topics fall back to the nearest entry.
- **Your fix:** set `ANTHROPIC_API_KEY`. The catalog is only a fallback.

### 3.8 Posters use Pillow's plain default font on Windows — CONFIG
- **Why:** `FONT_*_PATH` defaults point to `/usr/share/fonts/truetype/lato/…`, which do not exist on Windows. `poster_renderer.py` then silently uses `ImageFont.load_default`.
- **Your fix:** in `.env`, for example:
  ```
  FONT_BLACK_PATH=C:/Windows/Fonts/ariblk.ttf
  FONT_BOLD_PATH=C:/Windows/Fonts/arialbd.ttf
  FONT_REGULAR_PATH=C:/Windows/Fonts/arial.ttf
  ```
  Or install Lato and point to its `.ttf` files.

### 3.9 Offline voice is an ambient tone, not speech — CONFIG
- **Why:** with no ElevenLabs or OpenAI key, `TTSService` produces an `offline_ambient` sine pad as a placeholder.
- **Your fix:** set `ELEVENLABS_API_KEY` + `ELEVENLABS_VOICE_ID`, or `OPENAI_API_KEY`. Remote TTS now runs four scenes in parallel.

### 3.10 Slow test suite (2.5–4 min) — OPTIONAL
- **Why:** several tests render real videos with FFmpeg (the slowest takes about 30 s).
- **Fix:** `pip install pytest-xdist` and run `pytest -n auto` to use all CPU cores.

### 3.11 Known open gaps (from the existing architecture audit, not new failures)
`IndependentAIAuditor`, `EvaluationAggregator`, and the `CreativeMemory` store are specified but not implemented. Post-render `VerificationCriterion` checks are not evaluated automatically. The evaluator is uncalibrated because there are no human-labelled benchmarks yet. See `docs/control-center/ARCHITECTURE.md` §1.2.

---

## 4. Quick start (Windows)

```powershell
copy .env.example .env      # then fill in ANTHROPIC_API_KEY (+ optional OPENALEX_API_KEY, OPENAI_API_KEY)
.venv-win\Scripts\python.exe -m app.cli --control-center                     # UI + API on http://127.0.0.1:8000
.venv-win\Scripts\python.exe -m app.cli "Find recent AI research on <topic>" --auto
.venv-win\Scripts\python.exe -m pytest -q                                     # tests (always offline)
```

## 5. Recommended `.env` for best results

```
LLM_PROVIDER=auto
ANTHROPIC_API_KEY=<your key>
ANTHROPIC_EFFORT=medium        # use low for faster/cheaper runs
OPENALEX_API_KEY=<free key>
OPENAI_API_KEY=<optional: images + TTS>
IMAGE_PROVIDER=openai          # or procedural for speed
IMAGE_CONCURRENCY=3
```
