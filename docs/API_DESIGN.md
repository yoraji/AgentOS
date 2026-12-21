# AgentOS API Design

**Version:** 3.1 + Control Center v1.0 · **Date:** December 14, 2026
**Implementation:** FastAPI (`app/main.py`, `app/api/routes.py`, `app/api/control_center.py`), Pydantic v2 schemas (`app/schemas.py`, `app/control_center/contracts.py`)
**Interactive docs:** `http://127.0.0.1:8000/docs` when running `python -m app.cli --control-center` (or `uvicorn app.main:app --reload`)

---

## 1. Design principles

1. **Typed contracts:** every request body and structured response is a Pydantic v2 model. Invalid payloads are rejected with HTTP `422 Unprocessable Entity` before agent code runs.
2. **Four-agent core preserved:** `POST /api/v1/runs` (async, recommended) and `POST /api/v1/agents/run` (legacy sync) execute `ResearchAgent → ScriptAgent → QualityAgent → ProductionAgent`.
3. **Human approval is mandatory:** no endpoint publishes to TikTok. Successful pipeline runs return `publish_status="pending_human_approval"` (or `"blocked_by_quality_gate"` when quality checks fail) and enter the Human Approval queue.
4. **Offline-first:** research, audience, discovery, evaluation, and Control Center inspection work without paid keys; optional OpenAI/ElevenLabs/Pollinations backends activate only when configured.
5. **Authenticated local-first security:** all `/api/v1/*` endpoints require `Authorization: Bearer <token>` (or `X-AgentOS-Token`). Tokens are auto-generated in `output/.control_center_token` (`0600`) or supplied via `CONTROL_CENTER_TOKEN`. CORS is restricted to the Control Center origin and Vite dev server (`127.0.0.1:5173`); expensive endpoints are rate-limited; analytics imports are confined to `output/` and `imports/`; artifacts are confined to `output/` with an extension allowlist.

### Control Center error envelope
Control Center endpoints return consistent errors:
```json
{"error": {"code": "unauthorized|forbidden_path|not_found|validation_error|invalid_transition|already_decided|confirmation_required|rate_limited|payload_too_large|internal_error", "message": "...", "request_id": "req_..."}}
```
List endpoints return `{"items": [...], "total": int, "page": int, "page_size": int}`.

---

## 2. Conventions

- **Base path:** `/api/v1` (plus unversioned `GET /health`).
- **Encoding:** `application/json; charset=utf-8`.
- **Success status:** `200 OK` (all current endpoints use synchronous `200` responses; none return `201`/`202` yet).
- **Error envelope:** FastAPI `HTTPException` → `{"detail": "<message>"}`.
- **Common status codes:**
  - `200 OK` — request completed (check `approved` / `publish_status` in pipeline responses; HTTP 200 does not mean quality-gate approval).
  - `400 Bad Request` — invalid analytics file format or unparseable/corrupt analytics store.
  - `404 Not Found` — missing analytics file or unknown `experiment_id`.
  - `422 Unprocessable Entity` — Pydantic request validation failure.
  - `500 Internal Server Error` — unhandled agent/pipeline failure (detail includes exception text).

---

## 3. Endpoint reference

### 3.1 System

#### `GET /health`
Liveness probe.

- **Response `200`:** `{"status": "ok"}`

---

### 3.2 Core pipeline & research

#### `POST /api/v1/agents/run`
Runs `ContentOrchestrator` (optionally discovering a topic first).

- **Request (`OrchestrateRequest`):**

| Field | Type | Default | Constraints |
|---|---|---|---|
| `task` | `string \| null` | `null` | 5–400 chars (required unless `discover_topic=true`) |
| `target_duration_seconds` | `int \| null` | `null` | 15–90 (auto-recommended when omitted) |
| `max_react_iterations` | `int` | `8` | 2–10 |
| `produce_media` | `bool` | `true` | `false` stops after `QualityAgent` |
| `illustrate_scenes` | `bool` | `true` | `false` skips per-beat AI illustrations |
| `pillar` | `ContentPillar \| null` | `null` | `psychology_discipline`, `ai_technology_future`, `science_discoveries` |
| `use_feedback` | `bool` | `true` | Apply shrunk `PerformanceIntelligence` weights |
| `discover_topic` | `bool` | `false` | Select top ranked topic when `task` is omitted |

- **Response `200` (`OrchestrateResponse`):** `run_dir`, `research: ResearchBrief`, `script: LessonPackage`, `quality: QualityReport`, `audience: AudienceAssessment | null`, `production: ProductionResult | null`, `script_revisions`, `react_stop_reason`, `react_iterations`, `react_trace`, `publish_status`.
- **Errors:** `500` on discovery/research/network failure.

#### `POST /api/v1/research`
Runs `ResearchAgent` (ReAct) only.

- **Request (`ResearchRequest`):** `{"task": "...", "max_iterations": 8}` (`task` 5–400 chars; `max_iterations` 2–10).
- **Response `200` (`ResearchResponse`):** `brief: ResearchBrief`, `stop_reason`, `iterations`, `trace: list[dict]`, `evidence_metrics: EvidenceMetrics | null`, `discovery: dict | null` (questions, completion criteria, search log, per-source latency; `null` when only single-source tools ran).

---

### 3.3 Topic & audience intelligence

#### `POST /api/v1/topics/discover`
Ranks candidate topics.

- **Request (`TopicDiscoverRequest`):** `pillar` (optional), `limit` (1–20, default 6), `include_live` (default `true`), `fetch_feeds` (default `false`).
- **Response `200`:** `list[TopicCandidate]` (each with optional `assessment: AudienceAssessment`).

#### `POST /api/v1/audience/assess`
Computes `AudienceAssessment` (offline lexical rubric or LLM when configured).

- **Request (`AudienceAssessRequest`):** `topic` (3–300 chars), `pillar` (optional), `run_research` (default `false`; when `true`, runs `ResearchAgent` first), `max_react_iterations` (2–10, default 8).
- **Response `200`:** `AudienceAssessment` (`audience_score`, `evidence_score`, `evidence_gap`, `is_virality_prediction=false`, etc.).

---

### 3.4 Performance analytics & experiments

#### `POST /api/v1/analytics/import`
Imports a local TikTok Studio CSV/JSON export into `output/performance/videos.jsonl`.

- **Request (`AnalyticsImportRequest`):** `{"path": "export.csv", "link_runs": true}` (`path` 1–500 chars, **local server filesystem path**).
- **Response `200`:** `{"status": "ok", "imported": int, "total_stored": int, "linked_to_runs": int}`.
- **Errors:** `403` if outside allowlist; `404` if file missing; `400` for unsupported extension, invalid rows, or corrupt store; `413` if >10 MB.
- **Security note:** paths are confined to `output/` and `imports/`. For files elsewhere on disk, use `POST /api/v1/analytics/upload` (`{"filename": "export.csv", "content": "<text>", "link_runs": true}`).

#### `GET /api/v1/performance/insights`
Returns Bayesian-shrunk growth insights and recommended pillar weights.

- **Response `200`:** `PerformanceInsights` (`total_videos`, `total_views`, `min_sample_size`, `sufficient_data`, `pillar_ranking`, `hook_ranking`, `duration_ranking`, `top_converting_topics`, `underperforming_subjects`, `recommended_pillar_weights`, `preferred_hooks`, `notes`).

#### `POST /api/v1/experiments`
Creates a controlled `ContentExperiment`.

- **Request (`ExperimentCreateRequest`):** `name` (3–160 chars), `experiment_type`, `hypothesis` (5–400 chars), `topic` (optional), `min_views_per_variant` (≥1, default 500), `variants` (2–6 `ExperimentVariant`).
- **Response `200`:** `ContentExperiment` (`status="planned"`).

#### `POST /api/v1/experiments/{experiment_id}/evaluate`
Evaluates an experiment against imported `VideoPerformance` rows.

- **Response `200`:** `ContentExperiment` (`status="inconclusive"` or `"completed"` with `winner_variant_id` and `conclusion`).
- **Errors:** `404` for unknown `experiment_id`.

---

### 3.5 Legacy / direct generation routes

These routes use `EducatorAgent` directly (no ReAct research or `EvidenceGraph`).

| Method & path | Request model | Response model | Notes |
|---|---|---|---|
| `POST /api/v1/lessons` | `LessonCreateRequest` (`topic` 3–200 chars, `target_duration_seconds` 15–90, `audience_level`, `max_revisions` 0–4) | `LessonPackage` | Script JSON only |
| `POST /api/v1/lessons/image` | `LessonCreateRequest` | `LessonImageResponse` (`lesson`, `image_path`, `width`, `height`, `image_provider`, `quality_checks`) | Renders poster + self-heal pass |
| `POST /api/v1/lessons/character?force=false` | Query param `force` (default **`false`**) | `{"character_path": "..."}` | Returns existing character image unless `force=true` (rate-limited; paid image call if OpenAI key set) |
| `POST /api/v1/storyboards` | `VideoCreateRequest` (`topic`, `target_duration_seconds` 15–90) | `Storyboard` | Converts lesson beats to scenes |
| `POST /api/v1/videos` | `VideoCreateRequest` | `VideoCreateResponse` (`storyboard`, `video_path`, `audio_path`, `tts_provider`) | Renders MP4 directly |

---

## 4. CLI ↔ API ↔ Python mapping

| Capability | CLI (`python -m app.cli`) | FastAPI | Python class |
|---|---|---|---|
| Full pipeline | `<topic> --auto` | `POST /api/v1/agents/run` | `ContentOrchestrator.run` |
| Topic discovery | `--discover [--auto]` | `POST /api/v1/topics/discover` | `TopicDiscovery.discover` |
| ReAct research | `<task> --research-only` | `POST /api/v1/research` | `ResearchAgent.run` |
| Audience assessment | *(inside `--auto`)* | `POST /api/v1/audience/assess` | `AudienceIntelligence.assess` |
| Analytics import | `--import-analytics <path>` | `POST /api/v1/analytics/import` | `PerformanceIntelligence.import_file` |
| Growth insights | `--performance-report` | `GET /api/v1/performance/insights` | `PerformanceIntelligence.analyze` |
| **Post-render video evaluation** | **`--evaluate-video <path> [--report-out <json>]`** | **`POST /api/v1/runs/{run_id}/evaluate`, `GET /api/v1/evaluations/*`** | `EvaluationEngine.evaluate_video` |
| Selective creative revision | Not exposed yet | `POST /api/v1/runs/{run_id}/revisions`, `GET /api/v1/revisions` | `RevisionController.improve` |

### Post-render evaluation CLI contract (Phase 2)

```bash
python -m app.cli --evaluate-video output/<run>/final.mp4 \
  [--report-out output/evaluations/report.json] \
  [--evaluation-profile psychology_discipline] \
  [--require-narration]
```

- Saves a validated `EvaluationReport` JSON atomically (default `output/evaluations/<report_id>.json`).
- Exit codes: `0` = `evaluation_passed` (still `pending_human_approval`), `1` = `improvement_required`, `2` = `needs_more_evidence` / `pending_human_approval`, `3` = `blocked_by_quality_gate`, `4` = invalid/missing/corrupt media or evaluation error.

---

## 5. Future API design guidelines (not implemented)

When evaluation/revision endpoints are authorized in a later phase:

1. **Namespace:** `/api/v1/evaluations/*` with explicit `schema_version` and `rubric_version` in responses.
2. **Long-running jobs:** return `202 Accepted` with a `job_id` for full pipeline + media + evaluation runs instead of holding a 3-minute synchronous HTTP connection; keep `POST /agents/run` unchanged for backward compatibility.
3. **Path safety:** accept `run_id` (resolved under `settings.output_dir`) rather than arbitrary filesystem paths; keep uploaded files in a quarantined upload directory with extension/size limits.
4. **Authentication & authorization:** require an API token/OIDC identity before non-localhost binding; gate paid-media endpoints (`/agents/run`, `/lessons/image`, `/lessons/character`, `/videos`) behind rate limits and budget caps.
5. **Human approval:** publishing endpoints must require an explicit human `HumanReview` approval token; AI `evaluation_passed` must never be sufficient to publish.
6. **Error taxonomy:** distinguish `validation_error` (422), `quality_gate_blocked` (200 with blocked state), `capability_unavailable` (200 `needs_more_evidence` or 503 for required backends), and `upstream_provider_error` (502/504).

---

## 6. Control Center endpoints (`app/api/control_center.py`)

All endpoints below require `Authorization: Bearer <token>` and live under `/api/v1`.

### 6.1 System & capabilities
| Method & path | Response | Notes |
|---|---|---|
| `GET /system/overview` | `SystemOverview` | Health, agent states, run stats, recent events, priorities, capabilities |
| `GET /system/health` | `SystemHealth` | API, SQLite, disk, FFmpeg, fonts, active workers, redacted provider flags, process RSS/CPU, GPU (`unavailable`) |
| `GET /system/capabilities` | `list[CapabilityStatus]` | Verified `operational` / `partial` / `unavailable` status of all subsystems |
| `GET /system/providers` | `list[dict]` | Provider config with secrets redacted |
| `GET /system/metrics` | `dict` | Request count, error/auth-failure counts, average latency, uptime, process stats |
| `GET /system/logs` | `Page[dict]` | Filter by `run_id`, `level`, `search`; paginated |

### 6.2 Agents & tools
| Method & path | Response | Notes |
|---|---|---|
| `GET /agents` | `list[AgentSummary]` | 4 core agents + supporting subsystems with live execution stats |
| `GET /agents/{agent_id}` | `AgentDetail` | Redacted configuration, dependencies, recent executions, recent errors |
| `GET /tools` | `list[ToolSummary]` | Live JSON schemas, timeouts, permissions, call success/failure stats (read-only) |

### 6.3 Runs & live SSE
| Method & path | Status / Response | Notes |
|---|---|---|
| `POST /runs` | `202` → `RunSummary` | Spawns background worker thread; accepts `RunCreateRequest` (`task` or `discover_topic`, `target_duration_seconds`, `pillar`, `produce_media`, `illustrate_scenes`, `auto_evaluate`, `seed`, etc.) |
| `GET /runs` | `200` → `Page[RunSummary]` | `search`, `status`, `execution_type`, `date_from`, `date_to`, `sort_by`, `sort_order`, `page`, `page_size` |
| `GET /runs/{run_id}` | `200` → `RunDetail` | Research, audience, script, quality attempts, production, evaluations, revisions, approvals, errors, warnings, artifacts, lifecycle transitions |
| `GET /runs/{run_id}/events` | `200` → `list[RunEvent]` | Ordered by `seq`; supports `after_seq`, `event_type`, `limit` |
| `GET /runs/{run_id}/stream` | `200` → `text/event-stream` | SSE replay from `Last-Event-ID` header or `?after_seq=`, then live events + `: heartbeat` every 15s |
| `POST /runs/{run_id}/cancel` | `200` → `CancelResponse` | Cooperative cancellation (`cancelling` until worker confirms `cancelled`; `409` if already terminal) |
| `POST /runs/{run_id}/evaluate` | `200` → `EvaluationDetail` | Runs `EvaluationEngine` on the rendered MP4, persists report to `output/evaluations/` |
| `POST /runs/{run_id}/revisions` | `202` → `dict` | Starts `RevisionController.improve` in background (`max_attempts` 1–3) |

### 6.4 Approvals, Studio, Evaluations, Revisions, Research, Growth
| Method & path | Response | Notes |
|---|---|---|
| `GET /approvals` · `GET /approvals/{id}` | `Page[ApprovalSummary]` · `ApprovalSummary` | Filter by `status`, `run_id` |
| `POST /approvals/{id}/decision` | `200` → `ApprovalSummary` | Body: `{decision: approve\|reject\|request_revision, explanation, actor_id, confirm: true}`; writes `approval.json`; `approve` completes a waiting run |
| `GET /videos` · `GET /videos/{video_id}` | `Page[VideoSummary]` · `VideoDetail` | Versions use `<run_id>` for v1 and `<run_id>__v<n>` for revisions |
| `GET /videos/{video_id}/versions` | `list[VideoSummary]` | Immutable versions of the run |
| `GET /videos/{video_id}/compare?candidate=<vid>` | `dict` | Side-by-side metadata, beat diffs, track deltas, persisted `VersionEvaluator` comparison |
| `GET /evaluations` · `GET /evaluations/{report_id}` | `Page[EvaluationSummary]` · `EvaluationDetail` | Full 12-dimension report, gate decision, observations, video stream URL |
| `GET /revisions?run_id=` | `list[RevisionSummary]` | Immutable revision plans, reused/regenerated assets, comparisons |
| `GET /research` · `GET /research/{run_id}` · `GET /evidence/{run_id}` | Research & EvidenceGraph | Topic → brief → claim → EvidenceGraph → statement verdicts → script beats |
| `GET /memory` · `GET /auditor` | `availability: "unavailable"` | Explicit unavailable status + missing backend components (never mocked) |
| `GET /performance/videos` · `GET /performance/experiments` | Real imported analytics | Growth index + sample guard flags |
| `POST /analytics/upload` | `{status, imported, total_stored, linked_to_runs}` | Bounded (10 MB) CSV/JSON upload stored under `output/imports/` |
| `GET /artifacts/{relative_path}` | `FileResponse` | Confined to `output_dir`, allowlisted extensions, inline media streaming |
