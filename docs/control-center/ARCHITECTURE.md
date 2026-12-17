# AgentOS Control Center — Architecture Specification

**Version:** 1.0 · **Date:** December 14, 2026
**Status:** Phase 0 audit verified (127/127 existing tests passing); Phase 1 specification.

---

## 1. Verified Existing Architecture Map (Phase 0 Findings)

### 1.1 Core pipeline (operational)
- `ContentOrchestrator` (`app/services/orchestrator.py`) coordinates:
  `TopicDiscovery` (optional) → `ResearchAgent` (custom ReAct) → `AudienceIntelligence` → `ScriptAgent` (≤3 drafts) → `QualityAgent` (`EvidenceGraph` + dedupe + `LessonCriticAgent`) → `ProductionAgent` (poster, scenes, TTS, FFmpeg MP4).
- **ReAct engine** (`app/agent/react/`): `ReActEngine`, `ContextBuilder`, `ToolRegistry`, `ToolExecutor`, `ObservationHandler`, `StopController`. Bounded to ≤10 iterations, 150s wall clock, 3-repeat action guard, Pydantic argument validation, per-tool `asyncio.wait_for` timeout. Keyless mode uses deterministic `ReActPolicy`; `OPENAI_API_KEY` enables `LLMClient`.
- **Persistence today:** filesystem only under `output/`:
  - `output/<run_id>/orchestrator_result.json`, `research_brief.json`, `react_trace.json`, `audience_assessment.json`, `quality_report_<n>.json`, `script.json` / `lesson.json`, `evidence_graph.json`, `storyboard.json`, `scene_briefs.json`, `production_result.json`, `frames/`, `voiceover.wav`, `final.mp4`, optional `versions/v<n>/`.
  - Cross-run JSONL: `output/evidence_metrics.jsonl`, `output/audience_metrics.jsonl`.
  - Performance: `output/performance/videos.jsonl`, `experiments.json` (absent until first import).
  - Evaluations: `output/evaluations/<report_id>.json` (5 Phase 2 sample reports exist under `phase2_samples/`).
- **Existing FastAPI** (`app/main.py`, `app/api/routes.py`): 14 `/api/v1/*` routes + `GET /health`. All pipeline routes are synchronous (hold the HTTP request open), have **no auth, no CORS policy, no rate limiting, no run registry, no cancellation, and no approval store**.

### 1.2 Audit re-verification (spec §2.4 findings vs. code on disk)
| Audit finding | Verified state on December 14, 2026 |
|---|---|
| 1. `CreativeCritic` uses legacy 13-dim evaluation | **Confirmed.** `EvaluationEngine` wraps `CreativeCritic` and maps signals into the 12-dim `EvaluationReport` (`contracts.py`, `rubric.py`, `evaluator.py` implemented). |
| 2. `VideoAnalyzer` does not call `transcribe()` | **Resolved in Phase 2.** `video_analyzer.py` invokes `TranscriptionBackend.transcribe()` with timestamp validation; `NullTranscriptionBackend` abstains when unconfigured. |
| 3. `EvaluationContextBuilder` missing | **Resolved.** `context_builder.py` loads run metadata and builds `EvaluationContext`. |
| 4. `IndependentAIAuditor` missing | **Confirmed missing.** Only `EvaluatorConfig(role="auditor")` / `EvaluationDisagreement` contracts exist. Must be shown as unavailable. |
| 5. `EvaluationAggregator` missing | **Confirmed missing.** No runtime. |
| 6. `CreativeMemory` integration incomplete | **Confirmed missing runtime.** Only `CreativeLesson` / `EvidenceTier` models exist; no store. |
| 7. Unified creative engine missing | **Confirmed missing.** No `engine.py` closed-loop orchestrator. |
| 8. Post-render `VerificationCriterion` not auto-evaluated | **Confirmed.** `RevisionController` compares versions via legacy `VersionEvaluator`; `ImprovementPlan.verification_criteria` is never automatically checked against post-render measurements. |
| 9. No human-labeled benchmark / calibration | **Confirmed.** `EvaluatorReliabilityMonitor` reports `uncalibrated_no_human_labels`. |
| 10. Offline media limitations | **Confirmed.** `offline_ambient` produces a sine pad (no speech); `zoompan` saturates causing frozen tails; procedural image fallback is repetitive. |
| 11. API hardening & analytics defaults | **Confirmed.** `POST /analytics/import` reads arbitrary local paths; `POST /lessons/character` defaults `force=true`; no auth or rate limits. |

---

## 2. Existing API Inventory

| Method & Path | Status | Control Center treatment |
|---|---|---|
| `GET /health` | Public liveness | Kept public; used by health checks. |
| `POST /api/v1/agents/run` | Synchronous pipeline | Kept for compatibility; superseded in UI by async `POST /api/v1/runs` (`202` + `run_id`). |
| `POST /api/v1/research` | Synchronous ReAct research | Kept; UI uses async runs for observability. |
| `POST /api/v1/topics/discover` | Operational | Reused. |
| `POST /api/v1/audience/assess` | Operational | Reused. |
| `POST /api/v1/analytics/import` | **Hardened** | Confined to `output/` / `imports/` allowlist + bounded upload endpoint added. |
| `GET /api/v1/performance/insights` | Operational | Reused (0 videos → `sufficient_data=false`). |
| `POST /api/v1/experiments`, `POST /api/v1/experiments/{id}/evaluate` | Operational | Reused. |
| `POST /api/v1/lessons`, `/lessons/image`, `/storyboards`, `/videos` | Legacy direct paths | Kept, auth-protected. |
| `POST /api/v1/lessons/character` | **Hardened** | Default changed to `force=false`; paid regeneration requires explicit `force=true`. |

---

## 3. Proposed Control Center Architecture

```text
Browser (React + TypeScript SPA, served by FastAPI from frontend/dist)
   │  Authorization: Bearer <token>  (fetch + fetch-stream SSE)
   ▼
FastAPI HTTP Layer (app/api/control_center.py + hardened app/api/routes.py)
   │  Pydantic v2 contracts · auth dependency · rate limits · error envelope
   ▼
Application Services (app/control_center/)
   ├─ RunService          (async task lifecycle, cooperative cancellation)
   ├─ EventBus            (SQLite-persisted events + live pub/sub + SSE replay)
   ├─ ArtifactIndexer     (indexes existing output/* runs & evaluations)
   ├─ AgentRegistry       (live tool schemas, availability, execution stats)
   ├─ EvaluationService   (wraps EvaluationEngine, persists EvaluationReport)
   ├─ RevisionService     (wraps RevisionController, indexes immutable versions)
   ├─ ApprovalService     (human decisions, audit trail, approval.json)
   └─ SystemService       (health, providers, resources, logs, capabilities)
   ▼
AgentOS Core (unchanged business logic)
   ContentOrchestrator · 4 Agents · ReActEngine (+ optional event/cancel hooks)
   EvidenceGraph · EvaluationEngine · RevisionController · PerformanceIntelligence
   ▼
Persistence
   ├─ output/control_center.db  (SQLite WAL: run index, events, approvals, eval index)
   └─ output/<run_id>/*         (existing JSON/PNG/WAV/MP4 artifacts remain source of truth)
```

### Key architectural decisions
1. **SQLite as an index & control-plane store, not a second artifact source of truth.**
   - Why: filtering/pagination over runs/events/approvals and `Last-Event-ID` SSE replay need indexed queries; existing heavy artifacts (`EvidenceGraph`, `LessonPackage`, MP4s) stay in `output/<run_id>/` where CLI and agents already read/write them.
   - Zero new Python dependencies (`sqlite3` stdlib, WAL mode, `PRAGMA user_version` migrations).
2. **Additive hooks on `ReActEngine` and `ContentOrchestrator`.**
   - Optional `on_event` and `cancel_check` callbacks default to `None`; existing callers and all 127 tests are unaffected.
   - Events record structured decision summaries (`ReActDecision.thought`), tool name, **redacted** arguments, observation summary, status, and latency — never raw LLM prompts, credentials, or hidden context.
3. **React + TypeScript + Vite SPA served by FastAPI.**
   - Built once to `frontend/dist/` and mounted by FastAPI so a **single command** starts API + UI on `http://127.0.0.1:8000`.
   - No Next.js/Node server required in production/local launch; offline-first after `npm install`.
4. **Fetch-based SSE instead of native `EventSource`.**
   - Native `EventSource` cannot set `Authorization` headers. A `fetch` + `ReadableStream` SSE parser sends the Bearer token, supports `Last-Event-ID` resume, exponential-backoff reconnect, and degrades gracefully to REST polling.
5. **Honest capability flags.**
   - Every module reports `operational`, `partial`, or `unavailable` from backend introspection; unavailable subsystems render an explicit status page, never mock data.

---

## 4. Frontend Architecture

- **Location:** `frontend/` (React 18, TypeScript, Vite, React Router v6; custom CSS-variable design system; Vitest + Testing Library).
- **Toolchain:** local Linux Node LTS in `.tools/node` (gitignored) for reproducible WSL builds without Windows interop path issues.
- **Structure:**
  ```text
  frontend/src/
  ├── api/            # typed client, auth token store, SSE stream reader, error normalization
  ├── components/     # AppShell, StatusBadge, DataTable, Drawer, ConfirmDialog, VideoPlayer, JsonViewer
  ├── pages/          # 12 navigation modules + RunDetail + AgentDetail + VideoDetail + EvaluationDetail
  ├── hooks/          # useResource (loading/error/empty), useRunStream, usePagination
  ├── styles/         # dark charcoal/graphite theme, violet/blue accents, accessible focus states
  └── types/          # TypeScript mirrors of API contracts
  ```
- **UX rules:** explicit loading, empty, error (with retry), and unavailable states; timezone-aware timestamps (UTC ISO → local display with UTC tooltip); confirmation dialogs for cancel/approve/reject/revise; deep links between run ↔ video ↔ evaluation ↔ evidence ↔ approval.

---

## 5. API Contract Specification (`/api/v1`)

All Control Center endpoints require `Authorization: Bearer <token>` (or `X-AgentOS-Token`).
Errors use a consistent envelope:
```json
{"error": {"code": "not_found|validation_error|unauthorized|forbidden|conflict|rate_limited|internal_error", "message": "...", "request_id": "..."}}
```
Lists use `{"items": [...], "total": int, "page": int, "page_size": int}`.

| Resource | Endpoints |
|---|---|
| System | `GET /system/overview`, `GET /system/health`, `GET /system/providers`, `GET /system/logs`, `GET /system/capabilities` |
| Agents & Tools | `GET /agents`, `GET /agents/{agent_id}`, `GET /tools` |
| Runs | `POST /runs` (202), `GET /runs`, `GET /runs/{run_id}`, `GET /runs/{run_id}/events`, `GET /runs/{run_id}/stream` (SSE), `POST /runs/{run_id}/cancel`, `POST /runs/{run_id}/evaluate` |
| Approvals | `GET /approvals`, `GET /approvals/{approval_id}`, `POST /approvals/{approval_id}/decision` |
| Videos | `GET /videos`, `GET /videos/{video_id}`, `GET /videos/{video_id}/versions`, `GET /videos/{video_id}/compare` |
| Evaluations | `GET /evaluations`, `GET /evaluations/{report_id}` |
| Revisions | `GET /revisions`, `POST /runs/{run_id}/revisions` |
| Research & Evidence | `GET /research`, `GET /research/{run_id}`, `GET /evidence/{run_id}` |
| Memory & Auditor | `GET /memory`, `GET /auditor` (return explicit `availability="unavailable"` + reason) |
| Performance | `GET /performance/videos`, `GET /performance/experiments`, `POST /analytics/upload` (+ existing insights/import) |
| Artifacts | `GET /artifacts/{relative_path}` (confined to `output_dir`, allowlisted extensions, HTTP Range support) |

---

## 6. Data Model Specification (SQLite `output/control_center.db`)

- **`runs`**: `run_id` (PK), `topic`, `execution_type` (`pipeline|research|legacy|revision`), `status`, `created_at`, `started_at`, `completed_at`, `duration_ms`, `current_stage`, `cancel_requested` (0/1), `error`, `run_dir`, `has_video`, `publish_status`, `quality_approved`, `indexed_from_disk` (0/1).
- **`run_events`**: `seq` (INTEGER PK AUTOINCREMENT — global ordering & SSE cursor), `event_id` (UNIQUE), `run_id` (FK), `agent_id`, `event_type`, `timestamp`, `status`, `severity`, `correlation_id`, `provenance` (`live|historical_artifact`), `payload_json`. Index `(run_id, seq)`.
- **`approvals`**: `approval_id` (PK), `run_id`, `video_id`, `version`, `status` (`pending|approved|rejected|revision_requested`), `reason`, `proposed_action`, `requested_at`, `decided_at`, `actor_id`, `decision`, `explanation`.
- **`evaluations`**: `report_id` (PK), `run_id`, `video_id`, `version`, `created_at`, `decision_state`, `creative_score`, `factual_score`, `technical_score`, `report_path`.
- **`index_meta`**: `path` (PK), `mtime_ns`, `size`, `kind` — incremental re-indexing on startup.

---

## 7. Run Lifecycle & Permitted Transitions

```text
created ──▶ queued ──▶ running ──┬─▶ waiting_for_approval ──▶ completed (human approved)
   │           │          │      ├─▶ blocked (quality gate)
   │           │          │      ├─▶ completed (produce_media=false, script approved)
   │           │          │      ├─▶ failed
   │           │          │      └─▶ cancelling ──▶ cancelled (confirmed by worker)
   └───────────┴──────────┴──────────────────────▶ failed (interrupted_by_restart on boot)
```
- `POST /runs/{id}/cancel` sets `cancel_requested=1` and emits `run.cancel_requested`; status becomes `cancelling`. The worker checks the flag between pipeline stages and ReAct iterations, then transitions to `cancelled`. If the worker already finished, the API returns `409 Conflict` with the terminal state — never a false `cancelled`.
- On startup, any non-terminal DB run without a live worker is marked `failed` (`interrupted_by_restart`).

---

## 8. Event Model

Canonical event types:
`run.created`, `run.started`, `run.stage_started`, `run.stage_completed`, `run.cancel_requested`, `run.cancelled`, `run.completed`, `run.failed`,
`agent.started`, `agent.decision_recorded`, `agent.completed`, `agent.failed`,
`tool.execution_started`, `tool.execution_completed`, `tool.execution_failed`,
`evaluation.started`, `evaluation.completed`, `evaluation.failed`,
`revision.started`, `revision.completed`, `revision.failed`,
`approval.requested`, `approval.granted`, `approval.rejected`, `approval.revision_requested`,
`artifact.created`.

Payloads carry `event_id`, `seq`, `run_id`, `agent_id`, `timestamp` (UTC ISO), `status`, `severity`, `correlation_id`, `provenance`, and `data` (redacted). Historical runs imported from `react_trace.json` are tagged `provenance="historical_artifact"` and use recorded step latencies/file mtimes rather than invented timestamps.

---

## 9. Authentication & Authorization Strategy

- **Local default:** bind `127.0.0.1`. On first launch, generate a 256-bit token stored at `output/.control_center_token` (`chmod 600`) or read `CONTROL_CENTER_TOKEN` from env.
- **Browser handoff:** `--control-center` opens `http://127.0.0.1:8000/#token=<token>`; the SPA moves it into `sessionStorage`, strips it from the URL, and sends `Authorization: Bearer <token>` on every request (including SSE). No cookies → no CSRF surface.
- **Enforcement:** FastAPI dependency on all `/api/v1/*` routes (constant-time `hmac.compare_digest`). `GET /health` and static SPA assets are public; SPA assets contain no secrets.
- **Additional protections:**
  - Recursive redaction of keys matching `key|token|secret|password|authorization|credential` in tool args, events, logs, and config.
  - Artifact paths resolved with `Path.resolve()` + `is_relative_to(output_dir)`; symlinks escaping root rejected; extension allowlist; 25 MB JSON body limit; 10 MB analytics upload limit.
  - In-memory sliding-window rate limit on expensive endpoints (`/runs`, `/evaluate`, `/revisions`, legacy generation).
  - CORS restricted to `http://127.0.0.1:5173` / `localhost:5173` (Vite dev) only.

---

## 10. Navigation & Page Structure

1. **Command Center** (`/`) — operational (health, agent states, run stats, activity, priorities).
2. **Agents** (`/agents`, `/agents/:id`) — operational (profiles, tools, stats, executions, errors).
3. **Runs** (`/runs`, `/runs/:id`) — operational (list/filter/sort/paginate, new run, live ReAct inspector, cancel).
4. **Creative Studio** (`/studio`, `/studio/:videoId`) — operational (library, player, scenes, version compare).
5. **Evaluation Center** (`/evaluations`, `/evaluations/:reportId`) — operational (12 dimensions, states, observations, timestamp jump, gates).
6. **Auditor** (`/auditor`) — **unavailable** (contracts only; no runtime).
7. **Improvement Center** (`/improvements`) — **partial** (`RevisionController` + version comparison operational via API; unified closed-loop engine & auto `VerificationCriterion` checks unavailable).
8. **Approvals** (`/approvals`) — operational (queue, preview, approve/reject/request revision with confirmation).
9. **Research & Evidence** (`/research`, `/research/:runId`) — operational (briefs, sources, claims, EvidenceGraph, statement verdicts).
10. **Creative Memory** (`/memory`) — **unavailable** (models only; no store).
11. **Audience Intelligence** (`/audience`) — **partial** (manual CSV/JSON import + shrunk growth index operational; 0 videos imported; no TikTok API).
12. **System Administration** (`/system`) — operational (health, providers, tools, logs, resources).

---

## 11. Implementation Roadmap

- **Phase 2 (Backend):** SQLite store, security/auth/redaction, event bus + SSE, `ReActEngine`/`ContentOrchestrator` hooks, `RunService`, `ArtifactIndexer`, `EvaluationService`, `ApprovalService`, `SystemService`, `/api/v1` routes, hardening of legacy routes, CLI `--control-center` launcher.
- **Phase 3 (Frontend foundation):** Vite + React + TS scaffold, local Node toolchain, design system, API client + auth gate, AppShell + router, shared components.
- **Phase 4 (Core modules):** Command Center, Agents, Runs + Run Inspector, Creative Studio, Evaluation Center, Approvals, System Administration.
- **Phase 5 (Advanced modules):** Research & Evidence explorer, Improvement Center, Audience Intelligence, explicit unavailable states for Auditor & Creative Memory.
- **Phase 6 (Validation):** backend unit/API/SSE/security tests, frontend component tests, real offline end-to-end run (run → live events → video → evaluation → timestamp weakness → approval), docs & final report.

---

## 12. Dependency & Risk Assessment

| Choice | Dependency impact | Risk & mitigation |
|---|---|---|
| Backend | **0 new Python packages** (`sqlite3`, `hmac`, `secrets`, `asyncio` stdlib + existing FastAPI/Pydantic/httpx) | SQLite concurrent writes → single-writer lock + WAL + short transactions. |
| Frontend | `react`, `react-dom`, `react-router-dom` + dev `vite`, `@vitejs/plugin-react`, `typescript`, `vitest`, `jsdom`, `@testing-library/*` | WSL/Windows npm interop → local `.tools/node` Linux toolchain; `frontend/dist` prebuilt and served by FastAPI. |
| Video seeking | FastAPI `FileResponse` | Large MP4 scrubbing → verify HTTP `Range` support; add bounded range responder if needed. |
| Long renders | In-process `asyncio` tasks | Process restart kills tasks → startup recovery marks interrupted runs `failed`; cooperative cancel checks between stages. |
| Legacy security | Hardened `analytics/import` & `lessons/character` | Path allowlist may reject external CSV paths → documented `imports/` folder + upload endpoint. |
