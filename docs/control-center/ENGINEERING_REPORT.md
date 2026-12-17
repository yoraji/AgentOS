# AgentOS Control Center — Final Engineering Report

**Date:** December 14, 2026 · **Version:** 1.0
**Verification baseline:** 127 pre-existing Python tests passing; 19 new backend Control Center tests passing; 13 new frontend Vitest tests passing; production Vite build passing; live HTTP 12-step acceptance flow verified on real AgentOS artifacts.

---

## A. What was built

A complete browser-based operational command center connected to real AgentOS functionality — no mock or simulated data.

| # | Module | Route | Status | What it does |
|---|---|---|---|---|
| 1 | Command Center | `/` | Operational | System health strip (API, SQLite, disk, FFmpeg, fonts, workers, provider flags, GPU), 8 run stat cards, agent/subsystem states, current priorities (failed runs, pending approvals, blocked evaluations, recent errors), live activity feed, verified capability matrix |
| 2 | Agent Observatory | `/agents`, `/agents/:id` | Operational | Profiles for all 4 core agents + 6 supporting subsystems, redacted configuration, dependencies, execution/error stats, read-only Tool Registry Explorer with JSON schemas, timeouts, permissions, and call stats |
| 3 | Run Management | `/runs` | Operational | Search, status/type/date filters, sorting, pagination, "New Run" async launcher |
| 4 | Run Execution Inspector | `/runs/:runId` | Operational | 8 tabs (Overview, Agent Timeline, Research & Script, Quality Gate, Video & Scenes, Evaluation, Revisions & Approvals, Artifacts), live fetch-based SSE with connection indicator, cooperative cancellation with confirmation |
| 5 | Creative Studio | `/studio`, `/studio/:videoId` | Operational | Video library with authenticated thumbnails, HTML5 player (play/pause, seek, fullscreen, download), scene inspector with jump-to-timestamp, script, transcript, asset manifest, side-by-side version comparison |
| 6 | Evaluation Center | `/evaluations`, `/evaluations/:reportId` | Operational | 12-dimension reports, explicit `FindingState` badges (missing data shown as `N/A`, never `0`), deterministic vs. semantic distinction, separate creative/factual/technical/predicted/observed tracks, timestamped weaknesses that seek the video player, EvidenceObservation provenance, gate decisions |
| 7 | Independent AI Auditor | `/auditor` | **Unavailable (honest)** | Displays verified missing components (`IndependentAIAuditor`, `EvaluationAggregator`) and intended design; never fabricates auditor findings |
| 8 | Improvement Center | `/improvements` | Partial (honest) | Lists immutable revisions with reused vs. regenerated assets and `VersionEvaluator` comparisons; triggers `RevisionController` in background; explicitly notes missing unified closed-loop engine and auto `VerificationCriterion` checks |
| 9 | Human Approval Center | `/approvals` | Operational | Filterable queue, inline video preview, evaluation scores, critical failures, warnings, Approve / Reject / Request Revision with mandatory confirmation checkbox + explanation, persisted audit trail |
| 10 | Research & Evidence Explorer | `/research`, `/research/:runId` | Operational | Briefs, sources, verbatim claims, limitations, interactive SVG EvidenceGraph (nodes/edges colored by type/relation), QualityAgent statement verdicts, script beat traceability |
| 11 | Creative Memory | `/memory` | **Unavailable (honest)** | Displays verified missing runtime/store and intended 3-tier evidence model |
| 12 | Audience Intelligence | `/audience` | Partial (honest) | Clear separation of predicted potential vs. AI score vs. observed performance, TikTok CSV/JSON upload, sample guard (`0/5` currently), Bayesian-shrunk pillar/hook/duration rankings, growth index, experiments |
| 13 | System Administration | `/system` | Operational | API request/latency/auth-failure metrics, process CPU/RSS/load, disk usage, redacted provider cards, correlated log viewer with tracebacks, capability matrix |

---

## B. Architecture

```text
React 18 + TypeScript SPA (frontend/dist served by FastAPI)
  │  fetch + Authorization: Bearer <token>  ·  fetch-stream SSE (Last-Event-ID resume)
  ▼
FastAPI HTTP layer (app/main.py, app/api/control_center.py, app/api/routes.py)
  │  Pydantic v2 validation · auth dependency · rate limits · error envelope · body limits
  ▼
Application services (app/control_center/)
  RunService · EventBus · ArtifactIndexer · AgentRegistry · EvaluationService
  ApprovalService · SystemService · ControlCenterContainer
  ▼
AgentOS core (preserved)
  ContentOrchestrator (+ optional run_id / on_event / cancel_check)
  ResearchAgent · ScriptAgent · QualityAgent · ProductionAgent
  ReActEngine (+ optional on_event / cancel_check) · EvidenceGraph
  EvaluationEngine · RevisionController · PerformanceIntelligence
  ▼
Persistence
  output/control_center.db (SQLite WAL control-plane index & event log)
  output/<run_id>/*        (existing JSON/PNG/WAV/MP4 artifacts remain source of truth)
```

Key decisions:
- **Zero new Python dependencies** (`sqlite3`, `hmac`, `secrets`, `threading` stdlib).
- **Single connection reuse during indexing** (`threading.local` session) reduced cold-start indexing of 24 real runs from >23s (timeout on NTFS/WSL) to **0.86–3.5s**.
- **Read-only historical indexing:** the indexer never writes into historical run folders; `approval.json` is written only on real human decisions or new run completion.
- **Honest cooperative cancellation:** `POST /runs/{id}/cancel` sets `cancelling`; only the worker transitions to `cancelled` after observing the flag between stages/ReAct steps.

---

## C. Existing AgentOS integration

- **Four agents preserved:** no pipeline agent was rewritten or replaced. `ContentOrchestrator` gained optional keyword arguments (`run_id`, `on_event`, `cancel_check`) that default to `None`; existing CLI/API callers and all 127 original tests are unaffected.
- **Custom ReAct preserved:** `ReActEngine` gained optional `on_event` / `cancel_check` hooks emitting `agent.started`, `agent.decision_recorded` (structured decision summary + selected action), `tool.execution_started`, `tool.execution_completed` / `tool.execution_failed`, `execution.stopped`, and `agent.completed` / `agent.failed`. No raw LLM prompts, credentials, or hidden context are emitted; all event payloads pass through recursive secret redaction before persistence and broadcast.
- **EvidenceGraph preserved:** `QualityAgent` and `EvaluationEngine` remain independent of creative/audience scores. In live testing, EvidenceGraph auto-blocked a hook containing an unverified epoch number (`unsupported_claim`).
- **EvaluationEngine wired to API:** `POST /runs/{id}/evaluate` and `auto_evaluate=true` run the Phase 2 `EvaluationEngine`, atomically save `output/evaluations/<report_id>.json`, and index results in SQLite.
- **RevisionController wired to API:** `POST /runs/{id}/revisions` runs selective revisions into immutable `versions/v<n>/`, surfaced in Improvement Center and Studio version comparison.
- **PerformanceIntelligence reused:** Audience Intelligence reads `output/performance/videos.jsonl` and `experiments.json` directly; no duplicate analytics store.

---

## D. API endpoints & test status

All `/api/v1/*` endpoints require Bearer authentication (`GET /health` is public).

| Group | Implemented endpoints | Tested |
|---|---|---|
| System | `GET /system/overview`, `/system/health`, `/system/capabilities`, `/system/providers`, `/system/metrics`, `/system/logs` | Unit + live HTTP |
| Agents & Tools | `GET /agents`, `GET /agents/{agent_id}`, `GET /tools` | Unit + frontend + live HTTP |
| Runs | `POST /runs` (202), `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/events`, `GET /runs/{id}/stream` (SSE), `POST /runs/{id}/cancel`, `POST /runs/{id}/evaluate`, `POST /runs/{id}/revisions` (202) | Unit + live HTTP (34 live SSE events in one run) |
| Approvals | `GET /approvals`, `GET /approvals/{id}`, `POST /approvals/{id}/decision` | Unit + frontend + live HTTP |
| Videos | `GET /videos`, `GET /videos/{id}`, `GET /videos/{id}/versions`, `GET /videos/{id}/compare?candidate=` | Unit + live HTTP |
| Evaluations | `GET /evaluations`, `GET /evaluations/{report_id}` | Unit + frontend + live HTTP |
| Revisions | `GET /revisions` | Unit + live HTTP |
| Research & Evidence | `GET /research`, `GET /research/{run_id}`, `GET /evidence/{run_id}` | Unit + live HTTP |
| Unavailable modules | `GET /memory`, `GET /auditor` | Unit + frontend |
| Performance | `GET /performance/videos`, `GET /performance/experiments`, `POST /analytics/upload` | Unit + live HTTP |
| Artifacts | `GET /artifacts/{relative_path}` | Unit (traversal, extension, MIME) + live MP4 bytes |
| Legacy (hardened) | All 14 pre-existing routes retained; auth enforced; `/analytics/import` confined to `output/` & `imports/`; `/lessons/character` defaults `force=false` | Unit |

---

## E. Data persistence

- **`output/control_center.db` (SQLite, WAL, `PRAGMA user_version=1`):**
  - `runs` — control-plane run state, timing, cancellation flag, publish/quality status.
  - `run_events` — append-only ordered events (`seq` AUTOINCREMENT) for replay, SSE resume, and agent/tool statistics. Historical imports are tagged `provenance="historical_artifact"`.
  - `approvals` — approval queue and immutable decisions (`actor_id`, `decided_at`, `explanation`).
  - `evaluations` — report index (track scores, decision state, report path).
  - `app_logs` — structured warnings/errors correlated by `run_id`.
  - `index_meta` — incremental mtime/size cache for fast startup.
- **Filesystem (unchanged source of truth for artifacts):** `output/<run_id>/*.json`, `frames/`, `voiceover.wav`, `final.mp4`, `versions/v<n>/`, `output/evaluations/*.json`, `output/performance/*`.
- **Restart recovery:** non-terminal runs left by a crashed/restarted process are marked `failed` (`interrupted_by_restart`) at startup rather than pretending to still run.

---

## F. Security

Implemented:
1. **Authentication:** 256-bit bearer token (`output/.control_center_token`, `0600`) or `CONTROL_CENTER_TOKEN`; constant-time `hmac.compare_digest`; enforced on every `/api/v1/*` route via FastAPI dependency.
2. **Browser token hygiene:** `#token=` URL fragment handoff → `sessionStorage` → stripped from URL/history; no cookies (no CSRF surface); authenticated `fetch` → Blob URLs for `<video>`/`<img>` so tokens never appear in media URLs or access logs.
3. **Authorization & confirmation:** approval decisions require `confirm=true` plus an explicit UI acknowledgment checkbox; double-decision returns `409`.
4. **Secret redaction:** recursive key-based redaction (`api_key`, `token`, `secret`, `password`, `authorization`, etc.) and inline `Bearer …` / `sk-…` pattern masking on tool arguments, observations, events, logs, and config.
5. **Filesystem confinement:** `resolve_artifact_path` resolves symlinks and enforces `is_relative_to(output_dir)` + extension allowlist; `/analytics/import` confined to `output/` and `imports/`; `/analytics/upload` capped at 10 MB with `.csv`/`.json` only.
6. **Abuse limits:** 1 MB default JSON body limit (12 MB on analytics upload), per-IP sliding-window rate limits on run/evaluation/revision/paid endpoints, CORS restricted to Control Center + Vite dev origins, security headers (`X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`).
7. **Loopback guard:** launcher refuses non-loopback binds without an explicit `CONTROL_CENTER_TOKEN`.

Remaining risks:
- Local HTTP (not TLS); do not expose to a network without a TLS reverse proxy and strong explicit token/OIDC.
- In-memory rate limiter resets on process restart and is per-process (single-worker local deployment).
- Authenticated Blob media loading buffers the video in browser memory (fine for 2–5 MB vertical clips; very large files would benefit from short-lived HMAC-signed Range URLs).

---

## G. Testing (actual results)

| Suite | Command | Result |
|---|---|---|
| Pre-existing backend baseline | `.venv/bin/python -m unittest discover -s tests` | **127/127 OK** (248.7s before Control Center changes) |
| Full backend suite (with Control Center) | `.venv/bin/python -m unittest discover -s tests -v` | **146/146 OK** (255.4s). Note: an earlier non-verbose run (`306.2s`) reported `FAILED (errors=1)` after `tail -n 8` truncated the traceback; re-running with full verbose logging on identical code passed **146/146 OK**. |
| Control Center backend suite | `.venv/bin/python -W error::ResourceWarning -m unittest tests.test_control_center` | **19/19 OK** (6.3s, zero resource warnings) |
| Frontend suite | `cd frontend && npm test` (Vitest + Testing Library) | **13/13 OK** (2.1s test time) |
| Frontend production build | `cd frontend && npm run build` (`tsc -b && vite build`) | **OK**, zero warnings (`304.9 kB` JS / `87.2 kB` gzip; `13.8 kB` CSS) |
| Live HTTP acceptance | `python -m app.cli --control-center --no-browser` + real `httpx` client | **Passed** (see below) |

**Bugs found and fixed by testing during this build:**
- Nested `asyncio.run` in `--control-center` launcher → made `run_control_center` async (`await server.serve()`).
- SSE heartbeat timeout cancelled `anext()` on an async generator, closing the subscription and crashing the stream → switched to `asyncio.Queue.get()` with safe timeout; added multi-heartbeat regression test.
- Sample evaluations with unmatched `video_id` crashed indexer fallback unpacking → fixed + regression test.
- Indexer wrote `approval.json` into legacy run dirs, mutating directory mtimes and inflating durations → indexing is now read-only for run folders and computes completion from artifact mtimes.
- Modal focus effect re-ran on each render and stole textarea focus after 1 character → `onClose` stored in ref; caught by approval test.
- Approval confirm button was clickable before acknowledgment → added `confirmDisabled`.

**Live end-to-end verification on `127.0.0.1:8000`:**
- Indexed 24 real historical run directories (10 waiting for approval, 6 blocked, 6 incomplete/failed, 2 completed) and 4 evaluation reports in 0.86s warm / 3.5s cold.
- Started real pipeline runs via `POST /api/v1/runs` → observed run in `GET /runs` → streamed **34 live SSE events** (including ReAct decisions, tool calls, evaluation, and `run.completed`) → inspected research/script → streamed rendered 1080×1920 MP4 (`ftyp` verified) → inspected 12-dimension evaluation with timestamped frozen-scene and EvidenceGraph findings → reviewed pending approval on the real habit video → recorded `request_revision` decision → verified state change and strictly ordered persisted history.

---

## H. Limitations (unavailable or incomplete modules)

1. **Independent AI Auditor & EvaluationAggregator:** unavailable (contracts only; no runtime).
2. **Creative Memory:** unavailable (models only; no persistent store, promotion, or rollback loop).
3. **Unified creative self-improvement engine:** missing; `RevisionController` works per-run but still uses the legacy 13-dimension `CreativeCritic` internally rather than the 12-dimension `EvaluationReport`.
4. **Post-render `VerificationCriterion` auto-evaluation:** not implemented in `RevisionController`.
5. **Evaluator calibration:** `EvaluatorReliabilityMonitor` exists, but no human-labeled benchmark dataset or completed calibration run exists (`uncalibrated_no_human_labels`).
6. **Offline media quality:** `offline_ambient` produces a sine pad without speech; `zoompan` saturates causing frozen tails; procedural images are visually repetitive (flagged by `EvaluationEngine` as near-duplicate scenes).
7. **Audience Intelligence:** manual CSV/JSON import only (no TikTok API); 0 real performance rows currently imported (`sufficient_data=false`).
8. **Gate policy difference (verified finding):** pre-production `QualityAgent` allows a script with `fact_check_score=8.0` (1/5 weakly matched sentences) to pass, whereas post-render `EvaluationEngine` auto-blocks any verified `unsupported_claim`. Left intact per the non-negotiable rule against weakening quality gates.

---

## I. Startup instructions

```bash
# From the repository root (/mnt/c/Users/a'b'c/Documents/AgentOs)
.venv/bin/python -m app.cli --control-center
```

- **Browser URL:** `http://127.0.0.1:8000` (opens automatically with `#token=<token>` once `/health` is ready)
- **API docs:** `http://127.0.0.1:8000/docs`
- **Headless start:** `.venv/bin/python -m app.cli --control-center --no-browser`
- **Token file:** `output/.control_center_token`

---

## J. Prioritized next steps

1. **Wire `VerificationCriterion` auto-checks + 12-dim `EvaluationReport` into `RevisionController`**, then build the unified closed-loop `CreativeSelfImprovementEngine` (opt-in after `ProductionAgent`).
2. **Human-labeled benchmark & evaluator calibration:** label a 20–30 video dataset across the 4 profiles, run `EvaluatorReliabilityMonitor`, and calibrate rubric anchors/thresholds.
3. **Fix offline media defects at the source:** replace saturating `zoompan` with continuous slow drift, eliminate fade-through-black dips, and integrate a local/offline TTS option.
4. **Implement `CreativeMemory`** (3-tier store, human promotion, rollback) and connect validated lessons to `RevisionController.memory_context`.
5. **Implement `IndependentAIAuditor` + `EvaluationAggregator`** with transparent disagreement resolution and human escalation.
6. **Scale media delivery & auth for larger deployments:** short-lived HMAC-signed Range URLs for large videos, persistent rate-limit store, and OIDC/reverse-proxy TLS if remote access is ever required.
7. **Import a 12-video controlled TikTok launch matrix** so each pillar/hook/duration bucket crosses the `min_bucket_size=3` threshold for real Bayesian feedback.
