# AgentOs — System Architecture & Creative Self-Improvement Engine Design

**Version:** 3.0 (core pipeline) → 3.1 (Evaluation Engine, Phases 1–2 implemented; Phases 3–8 pending)
**Date:** December 14, 2026 (Phase 2 sync; original design December 12, 2026)
**Editorial identity:** *"Understand yourself. Discover the future. Become more."*
**Primary objective:** Grow an English-speaking TikTok audience through verified, engaging, faceless cinematic anime videos — optimizing for audience growth and creative quality, not video volume.

---

## 0. Implementation Status (Verified December 14, 2026)

Sections 1–7 describe the verified core pipeline and baseline measurements. Sections 8–15 are the **3.1 design specification**; the table below distinguishes what is **actually implemented on disk** from design-only or partially wired items. **Phase 2** exposes the runnable evaluation path via `python -m app.cli --evaluate-video <path>` (see `docs/agents/EvaluationEngine.md` and `docs/API_DESIGN.md`). The 3.1 subsystem is not yet wired into `ContentOrchestrator` or `app/api/routes.py`.

| Module (`app/agent/creative/` unless noted) | Status | Verified notes |
|---|---|---|
| `video_analyzer.py`, `backends.py` | **Implemented (Phase 2)** | Deterministic FFmpeg + Pillow ROI diff, scene cuts, frozen tails, black/blank, repeats, audio levels/silence/speech-band heuristic. **Actually invokes `TranscriptionBackend.transcribe()`** on extracted 16 kHz WAV with duration-bounded segment validation. Caption checks: word count, reading speed (CPS/WPM), bright-glyph safe-zone bbox on `overlay_*.png`, speech-window presence, and timing drift. Optional VLM keyframe descriptions with timestamp snapping and score clamping. |
| `context_builder.py`, `evidence.py`, `evaluator.py` (`EvaluationEngine`) | **Phase 2 implemented** | Runnable `EvaluationContextBuilder → VideoAnalyzer → EvidenceObservation → 12-dimension EvaluationReport → evaluate_gate` path. Explicit `FindingState` per dimension (`evaluated`, `insufficient_evidence`, `not_evaluated`, `evaluation_error`); abstains on semantic-only dimensions without VLM/ASR. |
| `critic.py` (`CreativeCritic`) | **Implemented (reused by `EvaluationEngine`)** | Legacy 13-dim heuristic signals mapped into 12-dimension findings; substantive closing takeaways no longer misclassified as CTA-only. |
| `improvement_planner.py`, `asset_graph.py`, `revision_controller.py`, `version_evaluator.py` | **Implemented & regression-tested** | Minimal change-set planning (non-hook text edits preserve scene images), content-addressed DAG invalidation, ReAct selective regeneration into immutable `versions/v<n>/` (never deletes prior versions), targeted per-beat `EvidenceGraph` check, factual/technical/dimension regression vetoes, best-version vs. human-approval separation. Not wired to autonomous post-render loop yet. |
| `policy.py` (`CreativePolicy`) | **Implemented** | Threshold gate including `retention_structure`; legacy `CreativeOutcome` enum. |
| `contracts.py`, `rubric.py`, `gates.py` | **Phases 1–2 implemented** | Versioned (`3.1.0`) contracts separating `EvidenceObservation` / `EvaluationInterpretation` / `ImprovementHypothesis`; `FindingState` + `limitations`; 12-dimension rubric + 4 content profiles; 7 explicit `EvaluationDecisionState`s with evidence-weighted blocking rules. |
| `reliability.py` (`EvaluatorReliabilityMonitor`) | **Phase 1 implemented** | Repeated-run consistency (grouped per evaluator/model/rubric version), human–AI agreement, FP/FN and critical-failure recall (from human-confirmed codes only), pairwise agreement, calibration bins, cost/latency. Refuses to claim calibration without completed `HumanReview` labels. |
| `app/cli.py` (`--evaluate-video`) | **Phase 2 implemented** | Validates local MP4, prints dimension states/weaknesses/gate reasons, saves atomic `EvaluationReport` JSON (default `output/evaluations/<report_id>.json`), returns exit codes `0`/`1`/`2`/`3`/`4`. |
| `CreativeMemory` / `EvaluationMemory` | **Not implemented** | Only `CreativeLesson` / `EvidenceTier` models exist; no persistence store. |
| `IndependentAIAuditor`, `EvaluationAggregator` | **Not implemented** | Contracts exist (`EvaluatorConfig`, `EvaluationDisagreement`); no auditor/aggregator runtime yet. |
| `engine.py` (autonomous loop), benchmark dataset | **Not implemented** | No `--improve-video` flag or `improve_creative` orchestrator flag. Control Center API routes now exist (`/api/v1/runs/{id}/evaluate`, `/api/v1/evaluations/*`, `/api/v1/runs/{id}/revisions`, `/api/v1/revisions`); see `docs/control-center/ARCHITECTURE.md`. |

**Test command:** `.venv/bin/python -m unittest discover -s tests -v`

**Security posture (updated December 14, 2026 — Control Center):** All `/api/v1/*` routes now require a Bearer token (`Authorization: Bearer <token>`, auto-generated at `output/.control_center_token` with `0600` permissions or set via `CONTROL_CENTER_TOKEN`). `POST /api/v1/analytics/import` is confined to `output/` and `imports/` (use `POST /api/v1/analytics/upload` for external exports), `POST /api/v1/lessons/character` defaults to `force=false`, expensive endpoints are rate-limited, and artifacts are served only from allowlisted paths under `output/`. Bind to `127.0.0.1` unless deploying behind proper TLS and an explicit strong token.

**AgentOS Control Center:** A browser-based React + TypeScript operational interface is served directly by FastAPI at `http://127.0.0.1:8000` (launch with `python -m app.cli --control-center`). See `docs/control-center/ARCHITECTURE.md`, `docs/control-center/SETUP.md`, and `docs/control-center/ENGINEERING_REPORT.md`.

---

## Table of Contents

1. [Engineering Principles & Non-Negotiable Constraints](#1-engineering-principles--non-negotiable-constraints)
2. [Current System Architecture (AgentOs 3.0)](#2-current-system-architecture-agentos-30)
3. [Module-by-Module Reference](#3-module-by-module-reference)
4. [Data Schemas & Persistence Layout](#4-data-schemas--persistence-layout)
5. [Interfaces: CLI & FastAPI](#5-interfaces-cli--fastapi)
6. [Phase 0 Baseline Measurements on Real Rendered Videos](#6-phase-0-baseline-measurements-on-real-rendered-videos)
7. [Gap Analysis: AgentOs 3.0 → 3.1](#7-gap-analysis-agentos-30--31)
8. [Proposed AgentOs 3.1 Architecture: Creative Self-Improvement Engine](#8-proposed-agentos-31-architecture-creative-self-improvement-engine)
9. [Component Specifications](#9-component-specifications)
10. [Selective Regeneration, Asset DAG & Versioning](#10-selective-regeneration-asset-dag--versioning)
11. [Creative Quality Policy & Publishing Gate](#11-creative-quality-policy--publishing-gate)
12. [Integration Points & File Change Plan](#12-integration-points--file-change-plan)
13. [Dependency Assessment](#13-dependency-assessment)
14. [Risks & Mitigations](#14-risks--mitigations)
15. [Phased Implementation & Test Plan (Phases 1–7)](#15-phased-implementation--test-plan-phases-17)

---

## 1. Engineering Principles & Non-Negotiable Constraints

1. **Four-agent pipeline preserved:** `ResearchAgent → ScriptAgent → QualityAgent → ProductionAgent`. Supporting modules (Audience Intelligence, Topic Discovery, Performance Intelligence, Creative Self-Improvement Engine) coordinate around these four agents without adding new pipeline stages disguised as agents.
2. **Custom ReAct engine preserved:** `app/agent/react/` owns Thought → Action → Observation loops. No LangGraph or external agent framework is introduced.
3. **Tool security:** Agents can only call named tools registered in `ToolRegistry`, validated by Pydantic `args_model`. No shell, `eval`, `exec`, or arbitrary Python tools are ever exposed to an LLM. Tool failures become observations, not crashes.
4. **Factual integrity is independent of creative appeal:** `EvidenceGraph` verifies factual statements against per-source evidence. High audience appeal or creative scores can never override fact verification.
5. **Pydantic validation everywhere:** All tool arguments, briefs, assessments, evaluations, plans, and API payloads are typed Pydantic v2 models.
6. **Offline-first, zero new paid dependencies:** Every capability must have a deterministic offline mode using the Python standard library, Pillow, and `imageio-ffmpeg`. Optional LLM/VLM/TTS/ASR backends are validated at runtime with explicit fallback reporting.
7. **Human approval gate is mandatory:** Creative approval (`APPROVED`) only means a video met internal quality policy. Publishing status always remains `pending_human_approval` (or `blocked_by_quality_gate` / `human_review_required`). Nothing auto-publishes.

---

## 2. Current System Architecture (AgentOs 3.0)

### 2.1 High-Level Pipeline

```text
                        ┌─────────────────────────────────────────────────┐
                        │              Interfaces                         │
                        │   CLI (app/cli.py)  │  FastAPI (app/api/routes.py)│
                        └────────────────────────┬────────────────────────┘
                                                 │
                        ┌────────────────────────▼────────────────────────┐
                        │      ContentOrchestrator                        │
                        │      (app/services/orchestrator.py)             │
                        └───────┬───────────────────────────┬─────────────┘
                                │                           │
              ┌─────────────────▼──────────┐   ┌────────────▼──────────────────┐
              │ TopicDiscovery             │   │ PerformanceIntelligence       │
              │ (topic_discovery.py)       │   │ (performance_intelligence.py) │
              │ • Evergreen catalog        │   │ • Manual CSV/JSON import      │
              │ • OpenAlex + arXiv + RSS   │   │ • Shrunk growth insights      │
              │ • Manual trend signals     │   │ • Controlled experiments      │
              └─────────────────┬──────────┘   └────────────┬──────────────────┘
                                │  topic, pillar,            │ pillar_weights,
                                │  trend_signals             │ hook_prior
                                ▼                            ▼
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ 1. ResearchAgent (ReAct Orchestrator) — app/agent/research_agent.py     │
   │    ReActEngine: Thought → Action → Observation                          │
   │    Tools: search_arxiv / fetch_paper / extract_claims (AI preprints)    │
   │           search_references / fetch_reference / extract_reference_claims│
   │           assess_relevance                                              │
   │    Output: ResearchBrief + EvidenceGraph                                │
   └─────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ AudienceIntelligence — app/agent/audience_intelligence.py               │
   │    AudienceAssessment (6 audience dims + optional trend + evidence_score)│
   │    Flags evidence_gap when audience_score ≥ 7.0 and evidence_score < 6.0│
   └─────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ 2. ScriptAgent — app/agent/script_agent.py                              │
   │    20/30/45/60s beat layouts, pillar-aware attribution, pattern_change_beat│
   │    Output: LessonPackage (beats with normalized ≤500-char visual_prompts)│
   └─────────────────────────────────┬───────────────────────────────────────┘
                                     ▼  (up to 3 drafts on rejection)
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ 3. QualityAgent — app/agent/quality_agent.py                            │
   │    • EvidenceGraph.verify_statement() per beat/sentence                 │
   │    • difflib duplicate check against output/*/lesson.json               │
   │    • LessonCriticAgent (pacing, hook, clarity, banned clichés, payoff)  │
   │    Output: QualityReport (approved, scores, evidence_metrics, graph)    │
   └─────────────────────────────────┬───────────────────────────────────────┘
                                     ▼  (only if quality.approved)
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ 4. ProductionAgent — app/agent/production_agent.py                      │
   │    LessonArtDirector → CinematicImageService → PosterRenderer           │
   │    → QualityVerifier (9 poster checks) → TTSService → VideoRenderer     │
   │    Output: ProductionResult (tiktok_lesson.png, frames/scene_*.png,     │
   │            voiceover.wav, final.mp4, publish_status=pending_human_approval)│
   └─────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Directory Layout (Existing)

```text
AgentOs/
├── app/
│   ├── main.py                     # FastAPI app ("AgentOs Sensei API", v0.1.0) + /health
│   ├── config.py                   # Settings (py`dantic-settings): API keys, paths, 1080x1920@24fps, safe zones
│   ├── schemas.py                  # All shared Pydantic models & enums
│   ├── cli.py                      # Async argparse CLI entrypoint (python -m app.cli)
│   ├── api/
│   │   └── routes.py               # /api/v1/* endpoints
│   ├── agent/
│   │   ├── research_agent.py       # ResearchAgent + ResearchOfflinePolicy + arXiv tools
│   │   ├── reference_sources.py    # OpenAlex client + EVERGREEN_TOPICS + reference brief builder
│   │   ├── topic_discovery.py      # TopicDiscovery + trend CSV/JSON parser
│   │   ├── audience_intelligence.py# AudienceIntelligence + pillar classifier + scoring rubric
│   │   ├── performance_intelligence.py # VideoPerformance import, growth index, insights, experiments
│   │   ├── script_agent.py         # ScriptAgent (LLM + deterministic retention composer)
│   │   ├── quality_agent.py        # QualityAgent (fact-check + dedupe + critic)
│   │   ├── production_agent.py     # ProductionAgent (poster + scenes + TTS + MP4)
│   │   ├── evidence_graph.py       # EvidenceGraph (nodes, edges, statement verification)
│   │   ├── critic.py               # LessonCriticAgent (script-level heuristic + optional LLM review)
│   │   ├── art_director.py         # LessonArtDirector (VisualBrief generation)
│   │   ├── prompt_utils.py         # normalize_visual_prompt (≤500 chars, preserves anchors/negatives)
│   │   ├── educator_agent.py       # Legacy/direct single-topic lesson generator (non-ReAct path)
│   │   ├── educator_persona.py     # Prompts, SENSEI_CHARACTER_ANCHOR, ANIME_FILM_STYLE, BEAT_VISUALS
│   │   ├── llm.py                  # LLMClient (OpenAI-compatible JSON chat + schema repair retry)
│   │   └── react/
│   │       ├── engine.py           # ReActEngine loop
│   │       ├── state.py            # ReActDecision, ReActStep, ReActState
│   │       ├── registry.py         # ToolRegistry + ToolDefinition
│   │       ├── executor.py         # ToolExecutor (validation, timeout, error capture)
│   │       ├── observation.py      # ObservationHandler (records ReActStep)
│   │       ├── stop.py             # StopController (iteration, wall-clock, repeated-action guards)
│   │       └── context.py          # ContextBuilder (system prompt with tool JSON schemas)
│   └── services/
│       ├── orchestrator.py         # ContentOrchestrator (3.0 pipeline + iteration evaluation)
│       ├── pipeline.py             # Legacy VideoPipeline
│       ├── lesson_pipeline.py      # LessonPipeline (single-topic poster generation)
│       ├── image_generator.py      # CinematicImageService (OpenAI / Pollinations / procedural)
│       ├── poster_renderer.py      # PosterRenderer (cover poster + video text/scrim overlays)
│       ├── renderer.py             # VideoRenderer (zoompan segments + concat + audio mux)
│       ├── tts.py                  # TTSService (ElevenLabs / OpenAI / offline ambient pad)
│       └── character_service.py    # CharacterService (assets/character/sensei.png)
├── assets/character/               # Character reference assets
├── output/                         # Run directories + cross-run JSONL metrics
└── tests/                          # 29 stdlib unittest tests (5 test modules)
```

---

## 3. Module-by-Module Reference

### 3.1 ReAct Engine (`app/agent/react/`)
- **`ReActEngine.run(agent_name, task, initial_artifacts)`:** loops until `StopController.check()` halts or the decision-maker returns `final`. Uses `LLMClient.complete_json(ReActDecision, ...)` when `OPENAI_API_KEY` is set (up to 2 parse failures tolerated), otherwise delegates to a deterministic `ReActPolicy`.
- **`ToolRegistry` / `ToolExecutor`:** tools declare `name`, `description`, `args_model: type[BaseModel]`, `handler`, and `timeout_seconds`. `ToolExecutor` rejects unregistered tools, validates arguments with Pydantic, runs under `asyncio.wait_for`, and returns `ToolResult(ok, data, error, latency_ms)`.
- **`StopController`:** clamps `max_iterations` to `[1, 10]`, enforces `max_wall_seconds` (default 150s), and halts if the exact same `(action, arguments)` repeats 3 times consecutively.
- **Reusable for 3.1:** `RevisionController` can reuse `ReActEngine`, `ToolRegistry`, `ToolExecutor`, and `StopController` directly with a revision-specific toolset and policy.

### 3.2 Research Agent & Reference Sources
- **Multi-source route (default when Claude decides):** `discover` → `extract_evidence`, repeated until the completion criteria hold. Code: `app/agent/discovery/`; details: `docs/agents/ResearchAgent.md`.

  ```
  Claude (ReActEngine) ── discover ──► QueryPlanner / redundancy check ──► DiscoveryExecutor ──► 6 sources in parallel
        ▲                                                                        │ partial results, cache, cooldowns
        │ RESEARCH STATUS: gaps, useful next steps                               ▼
        └── ResearchCompletionEvaluator ◄── DiscoverySession: normalize → deduplicate → EvidenceJudge.screen → assess
        │
        ├── extract_evidence ──► verbatim claims ──► EvidenceJudge.review ──► EvidenceGraph (+ provenance, independence, CONTRADICTS)
        └── final ──► final_check (may send the agent back, at most twice in a row) ──► brief built from extracted evidence only
  ```
- The two single-source routes below remain available as tools, and the no-LLM policy used by the test suite still follows them.
- **AI preprint route:** `search_arxiv` → `fetch_paper` → `extract_claims` → `assess_relevance`. Uses space-separated arXiv boolean queries (never literal `+`, which `httpx` encodes as `%2B`).
- **General topic route:** `search_references` → `fetch_reference` → `extract_reference_claims` → `assess_relevance`. Queries OpenAlex (`has_abstract:true,is_retracted:false`), reconstructs abstracts from inverted indexes, and pins canonical DOIs for evergreen topics (e.g., Steel 2007 `10.1037/0033-2909.133.1.65`, Lally 2010 `10.1002/ejsp.674`).
- **Budget-aware cross-checking:** at `max_iterations ≥ 7`, the offline policy fetches a second source when its rank clears the threshold.

### 3.3 Evidence Graph (`app/agent/evidence_graph.py`)
- **Nodes:** `SOURCE`, `CLAIM`, `LIMITATION`, `STATEMENT`, and `CONTEXT` (GitHub/Hacker News; ignored by every fact check).
- **Edges:** `REPORTS`, `LIMITS`, `CORROBORATES` (the model judged that two teams state the same result; without a model: cross-URL similarity ≥ 0.38, matching polarity), `CONTRADICTS` (two claims the model judged to disagree), `SUPPORTS`, `REFUTES`.
- **Statement verification (`verify_statement`):**
  - Strict per-source number consistency (`stmt_numbers - node_numbers` → reject).
  - Polarity-conflict detection (capability hype vs failure evidence).
  - Source nodes only support framing sentences; factual sentences must match `CLAIM`/`LIMITATION` nodes (similarity ≥ 0.38).
  - Rhetorical hooks (ending in `?` or `hook`-beat ≤14 words without numbers), connectors (≤6 words), framing markers, and prescriptive imperative takeaways (no numbers or empirical claim verbs) are explicitly tagged with `framing_kind`.

### 3.4 Audience Intelligence & Topic Discovery
- **`AudienceIntelligence`:** computes 6 weighted audience dimensions (curiosity 0.22, relevance 0.20, practical 0.16, shareability 0.16, emotional 0.14, accessibility 0.12) plus optional trend relevance (0.12, renormalized when `None`). `evidence_score` is computed independently from `EvidenceMetrics`.
- **`TopicDiscovery`:** merges evergreen topics, OpenAlex works, arXiv papers, optional RSS feeds, and manual `TrendSignal` files; deduplicates; ranks using audience/evidence scores + performance-feedback pillar weights and hook priors.

### 3.5 Script Agent, Critic & Prompt Normalization
- **`ScriptAgent`:** `DURATION_LAYOUTS` for 20/30/45/60s; plain-claim preference (avoids unexplained jargon); `_speakable_claim` extracts findings after reporting verbs; `_fit_budget` keeps beats within ±15% of `2.25 words/sec`; sets `pattern_change_beat`.
- **`LessonCriticAgent`:** heuristic review (pacing, hook ≤13 words, clarity, banned clichés, payoff/CTA, visual negative constraints) merged with optional LLM review when a key is present.
- **`normalize_visual_prompt`:** compacts verbose Sensei/style anchors, deduplicates clauses, preserves negative constraints (`no text`, `no watermark`, `no border`), and enforces `max_length=500`.

### 3.6 Production & Rendering Pipeline
- **`LessonArtDirector`:** builds `VisualBrief` (prompt, negative prompt, focal point, lighting, palette).
- **`CinematicImageService`:** tries OpenAI Images → Pollinations Flux (honors `Retry after Ns` within a 105s budget) → procedural dojo-and-glowing-scroll fallback.
- **`PosterRenderer`:** cover resizes + cinematic grade + gradient scrims; renders editorial header, hook, lower-third takeaway, and safe-zone manifest.
- **`QualityVerifier`:** 9 checks on the poster (1080×1920 resolution, PNG format, safe zones, unobstructed subject zone, contrast ≥4.5:1, sharpness, watermark-free corners, no artificial borders, no emojis).
- **`TTSService`:**
  - ElevenLabs / OpenAI: synthesizes per-scene WAVs (24 kHz mono), appends a 0.45s pause per scene, returns actual `scene_durations`.
  - Offline (`offline_ambient`): synthesizes a sine-wave pad (55 / 110 / 164.81 Hz + bell attack) matching each beat's estimated `duration_seconds`. **Contains no speech.**
- **`VideoRenderer`:**
  - Renders one RGBA overlay PNG per beat (`render_video_overlay`: header, scene counter `NN / MM`, tag, caption, progress bar).
  - Encodes each beat with FFmpeg `scale=1440:2560,crop=1440:2560,zoompan=...` + overlay + 0.25s fade-in/out to black.
  - Concatenates segments (`-c:v copy`) and muxes `voiceover.wav` (`-c:a aac -t total_duration`).

### 3.7 Performance Intelligence
- **Import:** parses TikTok Studio CSV/JSON exports with flexible column aliases, `MM:SS` durations, percentage rates, and traffic-source splits. Links rows to `orchestrator_result.json` (by `run_id` or title/hook similarity ≥ 0.72).
- **Growth index (`video_growth_index`):** retention 40% + shares/1k 25% + follows/1k 20% + saves/1k 15%; missing metrics are excluded and weights renormalized.
- **Feedback safety:** minimum 5 videos overall, 3 per bucket; Bayesian shrinkage (`prior_strength=3.0`); pillar weights blend 70% baseline + 30% shrunk growth share, capped at ±10 points.
- **Experiments:** 4 experiment types, per-variant view thresholds, `inconclusive` vs `completed` winner selection.

---

## 4. Data Schemas & Persistence Layout

### 4.1 Core Schema Groups (`app/schemas.py`)
| Group | Models |
|---|---|
| Storyboard / Lesson | `SceneType`, `Scene`, `Storyboard`, `LessonBeatType`, `LessonPlan`, `LessonBeat`, `LessonPackage`, `LessonCritique` |
| Research & Evidence | `ResearchSource`, `VerifiedClaim`, `EvidenceNodeType`, `EvidenceRelation`, `EvidenceNode`, `EvidenceEdge`, `EvidenceMetrics`, `StatementVerification`, `EvidenceGraphData`, `ResearchBrief` |
| Quality & Production | `ClaimCheck`, `QualityReport`, `ProductionResult`, `QualityCheck`, `VisualBrief` |
| Growth & Audience | `ContentPillar`, `HookType`, `TrendSignal`, `AudienceAssessment`, `TopicCandidate` |
| Performance & Experiments | `VideoPerformance`, `PerformanceInsights`, `ExperimentType`, `ExperimentVariant`, `ContentExperiment` |
| API Requests / Responses | `OrchestrateRequest`, `OrchestrateResponse`, `ResearchRequest/Response`, `TopicDiscoverRequest`, `AudienceAssessRequest`, `AnalyticsImportRequest`, `ExperimentCreateRequest`, `LessonCreateRequest`, `LessonImageResponse`, `VideoCreateRequest/Response` |

### 4.2 Run Persistence (`output/`)
```text
output/
├── evidence_metrics.jsonl                    # Cross-run factual verification metrics
├── audience_metrics.jsonl                    # Cross-run audience + evidence metrics
├── iteration_evaluation_<slug>.json          # ReAct budget benchmarks
├── trends.json | trends.csv                  # Optional manual trend signals
├── performance/
│   ├── videos.jsonl                          # Imported real TikTok analytics
│   └── experiments.json                      # Controlled experiment definitions & outcomes
└── <timestamp>-pipeline-<slug>/
    ├── research_brief.json
    ├── react_trace.json
    ├── audience_assessment.json
    ├── quality_report_<attempt>.json
    ├── script.json | lesson.json
    ├── evidence_graph.json
    ├── visual_brief.json | scene_briefs.json
    ├── tiktok_lesson.png
    ├── frames/
    │   ├── layout_manifest.json
    │   ├── raw_plate_*.{png,jpg}
    │   ├── scene_<idx>.png
    │   ├── scene_<idx>/raw_plate_*
    │   └── video/                            # overlay_<idx>.png, segment_<idx>.mp4, concat.txt
    ├── storyboard.json
    ├── voiceover.wav
    ├── final.mp4
    ├── production_result.json
    └── orchestrator_result.json
```

---

## 5. Interfaces: CLI & FastAPI

### 5.1 CLI (`python -m app.cli`)
| Flag | Purpose |
|---|---|
| `<topic> --auto` | Full 4-agent pipeline with Audience Intelligence |
| `--discover [--auto] [--pillar ...]` | Rank multi-pillar topics; with `--auto`, produce the top topic |
| `--research-only` | ReAct ResearchAgent trace + brief |
| `--eval-iterations` | Benchmark ReAct budgets (2/4/6/8) on Evidence Graph metrics |
| `--duration {20,30,45,60}` | Target duration (auto-recommended with `--auto` when omitted) |
| `--trend-file`, `--no-feedback` | Manual trend signals; disable performance weighting |
| `--import-analytics <path>`, `--performance-report` | Import TikTok CSV/JSON; print growth insights & experiments |
| `--image`, `--with-video`, `--lesson`, `--storyboard-only` | Direct single-topic lesson/poster/video paths |
| `--no-media`, `--no-illustrations`, `--max-iterations`, `--seed` | Execution controls |

### 5.2 FastAPI (`app/api/routes.py`, prefix `/api/v1`)
| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /api/v1/agents/run` | Run `ContentOrchestrator` |
| `POST /api/v1/research` | Run ReAct ResearchAgent only |
| `POST /api/v1/topics/discover` | Rank `TopicCandidate`s |
| `POST /api/v1/audience/assess` | Produce `AudienceAssessment` (optional live research) |
| `POST /api/v1/analytics/import` | Import TikTok CSV/JSON |
| `GET /api/v1/performance/insights` | Return `PerformanceInsights` |
| `POST /api/v1/experiments` | Create `ContentExperiment` |
| `POST /api/v1/experiments/{id}/evaluate` | Evaluate experiment |
| `POST /api/v1/lessons`, `/lessons/image`, `/lessons/character`, `/storyboards`, `/videos` | Legacy/direct generation routes |

---

## 6. Phase 0 Baseline Measurements on Real Rendered Videos

Two existing pipeline outputs were inspected directly with FFmpeg (`imageio-ffmpeg`) and Pillow frame differencing (center region `70×80` at 1 fps, grayscale mean absolute difference):

| Measurement | Habit Run (`20261212-234921`) | Procrastination Run (`20261212-233041`) |
|---|---|---|
| Container / Resolution | MP4, 1080×1920 (9:16), H.264 High, 24 fps | MP4, 1080×1920 (9:16), H.264 High, 24 fps |
| Duration | 31.60s (4 beats) | 47.90s (5 beats) |
| Audio stream | AAC mono 24 kHz, `mean_volume=-25.2 dB`, `max_volume=-19.1 dB` | AAC mono 24 kHz, `mean_volume=-25.1 dB`, `max_volume=-19.1 dB` |
| Spoken narration | **None** (`offline_ambient` sine pad) | **None** (`offline_ambient` sine pad) |
| FFmpeg `blackdetect` (`d=0.3`) | 0 events | 0 events |
| FFmpeg `freezedetect` (`n=0.003:d=2.0`) | 0 events | 0 events |
| FFmpeg `scene>0.20` cuts | 0 events | 0 events |
| Pillow 1s center diffs | **`0.0` for 4–5 consecutive seconds** at 8–12s, 18–22s, 27–29s | **`0.0` for up to 7 consecutive seconds** at 29–35s, 41–47s |

**Key diagnostic discoveries (not hardcoded — measured from the actual files):**
1. **`zoompan` saturation freezes longer beats:** `_render_segment` uses `zoompan=z='min(1.0+0.0007*on,1.08)'` (and `1.0014*on` capped at `1.12` for hooks). At 24 fps, `1.08×` is reached at frame ~114 (**4.8s**), after which the background is **100% pixel-static** for the remainder of the beat (up to 7s in the procrastination run). Pixel-noise `freezedetect` alone is insufficient; ROI-based frame-difference plateau detection is required.
2. **Fade-through-black transitions:** every segment applies `fade=t=in:d=0.25,fade=t=out:d=0.25`. At beat boundaries the screen dips toward black twice per transition (0.5s total), which gradual fade thresholds (`scene>0.20`, `blackdetect d=0.3`) do not flag as a cut.
3. **Missing voiceover in offline mode:** audio is a low-level ambient pad (`-25.2 dB` mean), with no speech formants or narration timing alignment.
4. **Static caption overlays:** `render_video_overlay` renders one static caption PNG per beat, so captions do not track narration phrases word-by-word.

---

## 7. Gap Analysis: AgentOs 3.0 → 3.1

| Capability | AgentOs 3.0 Today | Gap for 3.1 |
|---|---|---|
| Script evaluation | `LessonCriticAgent` scores text/pacing/clichés before rendering | Cannot see frozen frames, static compositions, fade dips, or missing voiceover in the rendered MP4 |
| Video inspection | `QualityVerifier` checks the **static poster PNG** only | No frame extraction, scene segmentation, visual-change curve, blank/repeat detection, or audio inspection on `final.mp4` |
| Observation provenance | Implicit (all heuristic checks treated equally) | Must tag every observation as `deterministic_measurement`, `model_interpretation`, or `human_assessment` |
| Critic scope | Pre-production script rubric | Need `CreativeEvaluation` over the rendered viewer experience (13 dimensions, timestamped weaknesses, retention risk points) |
| Revision execution | Re-runs up to 3 full scripts pre-production; `ProductionAgent` regenerates everything from scratch | Need selective beat/prompt/scene/audio regeneration with dependency invalidation and versioned outputs |
| Version comparison | None (last draft simply replaces `script.json`) | Need side-by-side `VersionComparison` with factual/technical regression gates |
| Memory | `output/*/lesson.json` dedupe + `PerformanceIntelligence` real metrics | Need structured `CreativeMemory` separating internal AI evaluations, human feedback, and real audience analytics, with rollback |
| Quality policy | Hardcoded thresholds in `QualityAgent` and `LessonCriticAgent` | Need configurable `CreativeQualityPolicy` (`APPROVED` / `NEEDS_REVISION` / `HUMAN_REVIEW_REQUIRED`) |

---

## 8. Proposed AgentOs 3.1 Architecture: Creative Self-Improvement Engine

### 8.1 Design Overview

The **Creative Self-Improvement Engine** is a subsystem under `app/agent/creative/`. It does **not** add a fifth content agent; it wraps the existing `ScriptAgent` and `ProductionAgent` in a bounded, versioned inspect → criticize → plan → revise → compare → learn loop.

```text
Research Agent → Script Agent → Quality Agent → Production Agent
                                                     │
                                                     ▼
                                              Rendered Video (v1)
                                                     │
                                                     ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │              Creative Self-Improvement Engine                        │
   │                                                                      │
   │  ┌──────────────────┐      ┌─────────────────────────────────────┐   │
   │  │ 1. VideoAnalyzer │─────▶│ 2. CreativeCritic                   │   │
   │  │ • FFmpeg/Pillow  │      │ • 13-dimension rubric               │   │
   │  │ • ROI diff/cuts  │      │ • Timestamped CreativeWeaknesses    │   │
   │  │ • Audio/silence  │      │ • Evidence confidence & provenance  │   │
   │  │ • Optional VLM   │      └──────────────┬──────────────────────┘   │
   │  └──────────────────┘                     │                          │
   │                                           ▼                          │
   │  ┌──────────────────┐      ┌─────────────────────────────────────┐   │
   │  │ 6. CreativeMemory│◀─────│ 5. VersionEvaluator                 │   │
   │  │ • 3 evidence tiers│     │ • v1 vs v2 delta + regression gates │   │
   │  │ • Revision history│     │ • Accept / Reject / Human review    │   │
   │  │ • Rollback        │     └──────────────┬──────────────────────┘   │
   │  └──────────────────┘                    │                          │
   │                                           │ (if NEEDS_REVISION and   │
   │                                           │  budget remains)         │
   │  ┌──────────────────┐      ┌─────────────▼───────────────────────┐   │
   │  │ ReActEngine      │◀────▶│ 4. RevisionController               │   │
   │  │ (bounded tools)  │      │ • Asset DAG invalidation            │   │
   │  └──────────────────┘      │ • Selective beat/scene/audio redo  │   │
   │                            │ • Writes versions/v2/ (never       │   │
   │  ┌──────────────────┐      │   overwrites v1)                   │   │
   │  │ 3. Improvement   │─────▶└──────────────┬──────────────────────┘   │
   │  │    Planner       │                     │                          │
   │  │ • Minimal change │                     ▼                          │
   │  │   set + owners   │              Rendered Video (v2) ──▶ re-analyze│
   │  └──────────────────┘                                                │
   │                                                                      │
   │  Policy: CreativeQualityPolicy (APPROVED / NEEDS_REVISION /          │
   │          HUMAN_REVIEW_REQUIRED)                                      │
   └──────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                  publish_status = "pending_human_approval"
```

### 8.2 Proposed Module Structure

```text
app/
├── config.py                          # + CreativeSettings fields (thresholds, budgets, backend toggles)
├── schemas.py                         # re-exports creative models (keeps single import surface)
├── agent/
│   └── creative/
│       ├── __init__.py                # Public exports
│       ├── models.py                  # Pydantic models & enums for 3.1 (no circular imports)
│       ├── policy.py                  # CreativeQualityPolicy + load/save + outcome decision
│       ├── backends.py                # Protocols: VisionBackend, TranscriptionBackend + health checks
│       ├── video_analyzer.py          # VideoAnalyzer (FFmpeg + Pillow ROI diff + audio inspection)
│       ├── critic.py                  # CreativeCritic (13-dimension rubric + weakness synthesis)
│       ├── improvement_planner.py     # ImprovementPlanner (minimal change set + component owners)
│       ├── revision_controller.py     # RevisionController (ReAct tool loop + selective regeneration)
│       ├── asset_graph.py             # AssetNode DAG, stable IDs, dependency invalidation, hashing
│       ├── version_evaluator.py       # VersionEvaluator (metric deltas + factual/technical regression)
│       ├── creative_memory.py         # CreativeMemory (3 evidence tiers, lessons, rollback, review)
│       └── engine.py                  # CreativeSelfImprovementEngine (coordinates the full loop)
├── services/
│   ├── orchestrator.py                # Optional hook: run creative loop after ProductionAgent
│   ├── renderer.py                    # + render_from_manifest() for selective scene reuse
│   ├── tts.py                         # + synthesize_beats() returning per-beat audio segments
│   └── production_agent.py            # Exposes scene-level regeneration helpers (reuses existing services)
├── api/routes.py                      # + /api/v1/creative/* endpoints
└── cli.py                             # + --evaluate-video, --improve-video, --compare-versions, --creative-report
tests/
├── fixtures/                          # Synthetic test video builder (generated on the fly in tmp dirs)
├── test_video_analyzer.py
├── test_creative_critic.py
├── test_improvement_planner.py
├── test_revision_controller.py
├── test_version_evaluator.py
├── test_creative_memory.py
└── test_creative_integration.py
```

**Schema placement decision:** new creative Pydantic models live in `app/agent/creative/models.py` and are re-exported from `app/schemas.py`. This avoids a 1,500-line `schemas.py` while preserving `from app.schemas import CreativeEvaluation` compatibility and avoiding circular imports (`models.py` imports only base types/enums from `app.schemas`).

---

## 9. Component Specifications

### 9.1 Observation Provenance (Cross-Cutting)

Every observation in 3.1 carries explicit provenance:

```python
class ObservationSource(str, Enum):
    DETERMINISTIC = "deterministic_measurement"
    MODEL = "model_interpretation"
    HUMAN = "human_assessment"
```

- **Deterministic:** pixel dimensions, duration, frame-diff scores, histogram distances, black/blank ratios, audio RMS/peak/clipping, silence intervals, file hashes. Reported as measured facts.
- **Model interpretation:** VLM/LLM judgments about metaphor quality, emotional atmosphere, or character consistency. Always tagged with `model_name` and `confidence`; never presented as ground truth.
- **Human assessment:** human ratings/corrections submitted via API/CLI.
- **Capability report:** `VideoAnalysisReport.capabilities` explicitly lists which checks ran (`frame_extraction`, `roi_motion`, `audio_levels`, `vlm_scene_relevance`, `asr_alignment`) and which were skipped/unavailable and why (e.g., `"vlm_unavailable: no vision-capable endpoint configured"`).

### 9.2 Component 1: `VideoAnalyzer` (`video_analyzer.py`, `backends.py`)

**Backend Protocols (dependency-injected):**
```python
class VisionBackend(Protocol):
    name: str
    async def is_available(self) -> bool: ...
    async def describe_frames(self, frames: list[Path], context: str) -> list[FrameInterpretation]: ...

class TranscriptionBackend(Protocol):
    name: str
    async def is_available(self) -> bool: ...
    async def transcribe(self, audio_path: Path) -> TranscriptResult: ...
```
- `NullVisionBackend` / `NullTranscriptionBackend` (default offline): `is_available()` returns `False`; analyzer records skipped capabilities explicitly.
- `OpenAIVisionBackend`: only activated after a lightweight health/models check confirms the configured model supports image input; falls back gracefully on 401/404/unsupported-model errors.
- **No assumption that `OPENAI_API_KEY` implies VLM availability.**

**Deterministic offline analysis pipeline:**
1. **Probe:** parse `ffmpeg -i` stderr for duration, resolution, fps, codecs, bitrate, audio channels/sample rate.
2. **Selective frame extraction:** extract frames at configurable intervals (default 1 fps + boundary frames) scaled to `90×160` (grayscale) for diffing, plus full-res JPEGs at representative beat midpoints for optional VLM inspection. Bounding memory by processing streaming chunks rather than loading all 1080×1920 frames.
3. **ROI visual-change curve:** compute mean absolute difference on:
   - **Center ROI** (excludes top/bottom text overlays and progress bar) → detects frozen/static scenes even under `zoompan`.
   - **Full frame** → detects transitions and caption changes.
4. **Scene boundary detection:** combine frame-diff spikes + low-luminance fade dips + optional `storyboard.json` beat durations to produce `SceneSegment(start, end, scene_index, mean_diff, frozen_ratio)`.
5. **Frozen/static detection:** flag intervals ≥ `static_min_seconds` (default 2.5s) where center-ROI diff ≤ `static_diff_threshold` (default 0.25/255).
6. **Black/blank detection:** mean luma < 12/255 (black) or near-zero spatial variance (blank card) for ≥ 0.3s.
7. **Repeated-scene detection:** 64-bit average-hash + downsampled histogram/SSIM-like correlation between scene keyframes; flag pairs with similarity ≥ 0.92 (excluding intentional overlays).
8. **Audio inspection (FFmpeg `astats` / `volumedetect` / `silencedetect` + WAV analysis):**
   - Stream presence, RMS/mean volume, peak volume, clipping ratio (samples ≥ 0.99 full scale).
   - Silence gaps ≥ 0.8s (`-35 dB` threshold) and their timestamps relative to scenes.
   - **Narration presence heuristic (offline):** distinguishes `offline_ambient` (pure stationary low-frequency sine pad, near-zero spectral flux above 300 Hz) from speech-like audio; if `require_narration=True` and only ambient pad or silence is present → `missing_narration` critical issue.
   - When an ASR backend is configured, aligns transcript words with scene boundaries.

**Output:** `VideoAnalysisReport` (all measurements tagged `ObservationSource.DETERMINISTIC`, model frames tagged `ObservationSource.MODEL`).

### 9.3 Component 2: `CreativeCritic` (`critic.py`)

**Rubric (13 dimensions, 0–10 each):**
`hook_strength`, `first_second_impact`, `story_progression`, `retention_structure`, `visual_quality`, `visual_variation`, `audio_quality`, `narration_quality`, `script_quality`, `emotional_engagement`, `payoff`, `shareability`, `brand_consistency`.

**How it scores offline (no VLM required):**
- Combines deterministic `VideoAnalysisReport` measurements + `LessonPackage` / `QualityReport` / `EvidenceGraph` context.
- Example deterministic mappings (transparent, documented, conservative):
  - `first_second_impact`: penalized if first 1.0s is black/blank, static title-only, or hook narration exceeds 2.5s without visual change.
  - `visual_variation`: penalized by repeated-scene pairs and frozen intervals (`frozen_seconds / duration`).
  - `audio_quality` / `narration_quality`: when `require_narration=True` and no speech is detected, capped low and flagged as critical; never pretends to judge voice naturalness without speech audio.
  - `script_quality` / `payoff`: reuses `LessonCriticAgent` findings (clichés, exposition length, payoff resolution).
  - `hook_strength`: combines script hook clarity with first-2s visual motion/change.
- **Optional LLM/VLM augmentation:** when configured and healthy, refines visual storytelling, metaphor relevance, and emotional engagement, tagging those scores `ObservationSource.MODEL`.

**Actionable weakness model (`CreativeWeakness`):**
- `description`, `severity` (`critical` / `major` / `minor`), `start_seconds`, `end_seconds`, `scene_index`, `beat_id`, `viewer_impact`, `recommended_correction`, `owner_component` (`script_agent` / `production_agent` / `tts_service` / `renderer` / `research_agent`), `source` (`ObservationSource`), `is_speculative` (bool — distinguishes measured defects from predicted audience drop-off).

**`CreativeEvaluation` fields:** `video_id`, `evaluation_id`, `version`, `overall_score`, `dimension_scores`, `strengths`, `weaknesses`, `critical_issues`, `scene_evaluations`, `hook_evaluation`, `retention_risk_points`, `audio_evaluation`, `payoff_evaluation`, `evidence_confidence`, `factual_integrity`, `evaluation_method`, `capabilities_unavailable`, `recommended_actions`, `improvement_priority`, `policy_outcome`.

### 9.4 Component 3: `ImprovementPlanner` (`improvement_planner.py`)

**Principle: smallest sufficient change set.**
- Groups weaknesses by root cause and dependency stage:
  1. **Factual (`research_agent`):** unsupported claim → must fix or remove claim with `EvidenceGraph` re-verification; never sensationalize verified research.
  2. **Script (`script_agent`):** weak hook, repetitive exposition, missing payoff → rewrite only affected beats, preserving verified claims and target duration.
  3. **Visual prompts / storyboard (`script_agent` + `art_director`):** unrelated or repetitive metaphor → regenerate only affected beats' `visual_prompt`.
  4. **Audio (`tts_service`):** missing narration, clipping, silence → regenerate affected beat audio or full voiceover track.
  5. **Rendering/motion (`renderer`):** frozen zoom tail, fade-through-black dip → adjust motion curve/transition without regenerating unchanged images.
- **Explicit dependency ordering:** script text change → invalidates that beat's TTS duration, caption overlay, and video segment; visual prompt change → invalidates that scene image + video segment; render-only change → reuses images and audio.
- **Preserves successful components:** strengths and unaffected beats are locked (`preserve_beat_ids`).
- **Output:** `RevisionPlan(plan_id, target_version, actions: list[PlannedAction], invalidated_assets, preserved_assets, expected_improvements, budget_estimate)`.

### 9.5 Component 4: `RevisionController` (`revision_controller.py`, `asset_graph.py`)

**Controlled orchestration with ReAct:**
- Registers strictly validated tools in a dedicated `ToolRegistry`:
  `analyze_video`, `evaluate_creative_quality`, `create_revision_plan`, `revise_script_beat`, `revise_visual_prompt`, `regenerate_scene`, `regenerate_voiceover`, `render_video`, `compare_video_versions`.
- Uses `ReActEngine` with a `RevisionOfflinePolicy` (deterministic plan execution offline) or LLM decisions (when configured), bounded by `StopController` (`max_revision_iterations`, wall-clock deadline, repeated-action guard) plus a **regeneration budget** (max scenes/images/TTS calls per run).
- **Never overwrites an approved version:** each version writes to `versions/v<n>/`. `current_best` pointer only advances when `VersionEvaluator` accepts the candidate.

### 9.6 Component 5: `VersionEvaluator` (`version_evaluator.py`)

Compares `CreativeEvaluation` of version A vs B:
- **Metric deltas:** overall + all 13 dimensions + scene-level improvements + technical checks.
- **Regression gates (any one blocks acceptance):**
  1. **Factual integrity:** `EvidenceGraph` unsupported rate increased, any new unsupported numeric claim, or research confidence dropped below threshold.
  2. **Technical integrity:** resolution/fps regression, new black/blank gaps, broken audio, duration drift > 15% from target.
  3. **Dimension floor:** any dimension drops by more than `max_regression_points` (default 1.0) without compensating critical-fix gain.
  4. **Minimum net improvement:** `overall_score_delta < min_improvement` (default 0.3) → reject as no meaningful improvement.
- **Low-confidence rule:** if `evaluation_method` lacks required signals (e.g., audio judgment requested without speech or VLM), outcome is `HUMAN_REVIEW_REQUIRED` rather than a fabricated verdict.
- **Output:** `VersionComparison(comparison_id, base_version, candidate_version, score_deltas, scene_deltas, improvements, regressions, factual_integrity_preserved, accepted, stop_reason, requires_human_review)`.

### 9.7 Component 6: `CreativeMemory` (`creative_memory.py`)

**Three strictly separated evidence tiers:**
```python
class EvidenceTier(str, Enum):
    INTERNAL_EVALUATION = "internal_creative_evaluation"  # AI critic judgments (hypotheses)
    HUMAN_FEEDBACK = "human_creative_feedback"            # Human reviews/corrections
    AUDIENCE_PERFORMANCE = "real_audience_performance"    # From PerformanceIntelligence only
```

**Stored records (`output/creative_memory/`):**
- `productions.jsonl` — video versions, hook types, visual styles, pacing patterns, critic scores, revision plans, comparisons, accepted/rejected decisions.
- `lessons.json` — versioned `CreativeLesson` entries:
  - `lesson_id`, `tier`, `scope` (pillar / hook_type / duration / renderer), `statement`, `supporting_video_ids`, `sample_size`, `confidence`, `status` (`hypothesis` / `testing` / `established` / `rejected` / `rolled_back`), `human_note`, `created_at`, `updated_at`, `history`.
- **Audience metrics are read from `PerformanceIntelligence`** (`load_videos()`, `analyze()`) — no duplicate analytics store.
- **Learning safety:**
  - Internal AI evaluations alone can never create an `established` lesson (max `hypothesis`).
  - `established` requires `sample_size ≥ min_sample_size` (default 5) real audience records (or explicit human promotion).
  - Human review endpoint/CLI can `confirm`, `correct`, or `reject` a lesson.
  - Rollback restores the previous lesson state and records an audit entry.
  - Bounded growth: cap stored frame interpretations and prune superseded hypotheses while retaining revision summaries.

---

## 10. Selective Regeneration, Asset DAG & Versioning

### 10.1 Stable Identifiers & Dependency Graph

```text
Run (run_id)
 └── Version (v1, v2, ...)
      ├── Script (script_hash)
      │    ├── beat:hook        (beat_id="beat_00", type=HOOK)
      │    ├── beat:explanation (beat_id="beat_01", type=EXPLANATION)
      │    ├── beat:example     (beat_id="beat_02", type=EXAMPLE)
      │    └── beat:takeaway    (beat_id="beat_03", type=TAKEAWAY)
      ├── Per-beat assets (content-addressed by SHA-256 of inputs + seed)
      │    ├── visual_prompt_<beat_id>   depends on: beat.narration/topic + metaphor directive
      │    ├── scene_image_<beat_id>     depends on: visual_prompt_<beat_id> + art_direction + seed
      │    ├── audio_seg_<beat_id>       depends on: beat.narration + voice_settings
      │    ├── overlay_<beat_id>         depends on: beat.caption + tag + progress
      │    └── segment_<beat_id>.mp4     depends on: scene_image + overlay + audio_seg + motion_profile
      └── final.mp4                      depends on: ordered segments + assembled voiceover.wav
```

### 10.2 Invalidation Rules

| Changed Component | Invalidated Downstream | Reused (Not Regenerated) |
|---|---|---|
| `beat_02.narration` | `audio_seg_02`, `voiceover.wav`, `overlay_02`, `segment_02.mp4`, `final.mp4` | `scene_image_00/01/03`, `audio_seg_00/01/03`, `scene_image_02` (if metaphor unchanged) |
| `beat_02.visual_prompt` | `scene_image_02`, `segment_02.mp4`, `final.mp4` | All audio, all other scene images, overlays |
| `motion_profile` (fix zoom freeze / fade dip) | `segment_*.mp4`, `final.mp4` | All images, audio, overlays, script |
| Unsupported factual claim | `brief` → affected `beat_*.narration` → downstream of those beats | Unrelated beats and scenes |

- **Hash check before execution:** `RevisionController` computes input hashes; if a regenerated asset's inputs are unchanged, it reuses the cached file (`regenerated_count` tracks actual provider calls).
- **Version preservation:** `versions/v1/` remains untouched on disk. If `v2` fails or regresses, `current_best` stays on `v1` (or `human_review_required`).

---

## 11. Creative Quality Policy & Publishing Gate

### 11.1 Configurable Policy (`CreativeQualityPolicy`)

Stored in `Settings` with optional JSON override (`output/creative_policy.json` or `--policy <path>`):

| Parameter | Conservative Default | Meaning |
|---|---|---|
| `min_overall_score` | `7.0` | Minimum weighted overall creative score (0–10) |
| `min_hook_score` | `6.5` | Minimum `hook_strength` |
| `min_first_second_score` | `6.0` | Minimum `first_second_impact` |
| `min_visual_score` | `6.0` | Minimum `visual_quality` |
| `min_visual_variation_score` | `6.0` | Minimum `visual_variation` |
| `min_audio_score` | `6.0` | Minimum `audio_quality` (enforced when `require_narration=True`) |
| `min_story_progression_score` | `6.0` | Minimum `story_progression` |
| `max_critical_issues` | `0` | Maximum unresolved critical issues allowed for `APPROVED` |
| `max_revision_attempts` | `2` | Maximum improvement loop iterations |
| `max_scene_regenerations` | `4` | Maximum image/TTS regenerations per run |
| `require_narration` | `False` (auto-detected) | Whether missing speech blocks approval |
| `min_revision_delta` | `0.3` | Minimum overall score gain to accept a revision |
| `revision_wall_clock_seconds` | `600.0` | Hard deadline for an improvement session |

### 11.2 Three Evaluation Outcomes

1. **`APPROVED`:** all thresholds met and `critical_issues ≤ max_critical_issues`. (Publishing status still `pending_human_approval`.)
2. **`NEEDS_REVISION`:** identifiable, correctable issues exist and revision budget remains.
3. **`HUMAN_REVIEW_REQUIRED`:** required assessment capability unavailable (e.g., narration required but only ambient pad exists and TTS key absent after budget exhausted), factual regression unresolved, repeated revisions fail to improve, or subjective/low-confidence decision.

---

## 12. Integration Points & File Change Plan

| Existing File | Planned Change (Minimal, Backward-Compatible) |
|---|---|
| `app/config.py` | Add creative policy/budget fields and optional vision/ASR backend settings (all defaulted) |
| `app/schemas.py` | Re-export creative models; add optional `creative` summary field to `OrchestrateResponse` (default `None` — existing JSON consumers unaffected) |
| `app/agent/production_agent.py` | Extract reusable `render_scene(idx, ...)` / `render_cover(...)` helpers; write per-beat asset manifest (`assets_manifest.json`) during `produce()` |
| `app/services/renderer.py` | Add `render_video(..., reuse_segments: dict[int, Path] \| None = None, motion_profile: MotionProfile \| None = None)`; fix `zoompan` saturation (oscillating/slow continuous drift) and optional crossfade/cut transitions |
| `app/services/poster_renderer.py` | No signature change; optional timed caption segments for future phrase-level captions |
| `app/services/tts.py` | Add `synthesize_beats()` returning per-beat WAV paths + durations so single-beat narration can be regenerated selectively |
| `app/services/orchestrator.py` | Add opt-in `improve_creative: bool = False` flag (default `False` so existing CLI/API behavior is unchanged unless requested) |
| `app/api/routes.py` | Add `/api/v1/creative/evaluate`, `/improve`, `/compare`, `/history/{video_id}`, `/memory` (`GET`), `/memory/review` (`POST`) |
| `app/cli.py` | Add `--evaluate-video`, `--improve-video`, `--compare-versions`, `--creative-report`, `--creative-policy` |
| `PROJECT_REPORT.md` | Append AgentOs 3.1 phase reports and before/after evidence |

---

## 13. Dependency Assessment

| Capability | Chosen Implementation | New Dependency? | Rationale |
|---|---|---|---|
| Video probing & frame extraction | `imageio-ffmpeg` (already in `requirements.txt`) | **No** | Provides static `ffmpeg` binary; parse stderr/rawvideo pipes |
| Frame diff, hashes, composition, black/blank detection | `Pillow` (`ImageChops`, `ImageStat`, `ImageFilter`, already installed) | **No** | Sufficient for downsampled ROI diffing, luma variance, histogram correlation, 64-bit average hash |
| Audio levels, silence, clipping | FFmpeg `volumedetect` / `silencedetect` / `astats` + stdlib `wave` / `array` / `math` | **No** | Accurate RMS/peak/clipping/silence without `numpy`/`librosa` |
| Data validation & schemas | `pydantic` v2 (already installed) | **No** | Consistent with entire codebase |
| Async orchestration & HTTP | `asyncio`, `httpx` (already installed) | **No** | Matches existing services |
| Optional VLM / ASR | HTTP via `httpx` behind `VisionBackend` / `TranscriptionBackend` protocols | **No** | Validated at runtime; explicit offline fallback |
| Agent loop | Existing `ReActEngine` | **No** | No LangGraph |
| Persistence | JSON / JSONL files with atomic writes | **No** | No Postgres/Redis/SQLite required at current scale |

**Conclusion:** AgentOs 3.1 can be implemented entirely with the existing 7 packages in `requirements.txt`. OpenCV, NumPy, LangGraph, and databases are unnecessary.

---

## 14. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| **Offline heuristics mistaken for true aesthetic judgment** | Explicit `ObservationSource` tags, `capabilities_unavailable` list, conservative scoring, and `HUMAN_REVIEW_REQUIRED` when confidence is low |
| **Infinite improvement loops / budget blowup** | `StopController` (iterations, wall clock, duplicate action) + `max_scene_regenerations` + `min_revision_delta` stopping rule |
| **Stale asset reuse after partial edit** | Content-addressed `asset_graph.py` hashes; downstream invalidation table; tests asserting unchanged scenes are not re-rendered and changed scenes never reuse stale files |
| **Failed revision overwrites good video** | Immutable `versions/v<n>/` directories; `current_best.json` updated only after `VersionEvaluator` acceptance |
| **Creative edits break factual accuracy** | Every revised script re-runs `QualityAgent` + `EvidenceGraph`; factual regression is a hard veto in `VersionEvaluator` |
| **AI critic scores treated as audience proof** | Three-tier `CreativeMemory`; internal scores capped at `hypothesis`; `established` requires real `PerformanceIntelligence` samples |
| **Breaking existing API/CLI contracts** | All new response fields optional with defaults; creative loop opt-in; full existing 29-test suite run after every phase |
| **Memory/disk growth from frames & versions** | Downsampled grayscale diffing in streaming chunks; configurable retention of raw extracted frames; bounded lesson history |

---

## 15. Phased Implementation & Test Plan (Phases 1–7)

### Phase 1 — Video Analyzer
- Implement `models.py` (analysis types), `backends.py`, `video_analyzer.py`.
- Analyze the real `output/20261212-234921-.../final.mp4` and `output/20261212-233041-.../final.mp4` as the first real evaluation cases.
- **Tests:** frame extraction, scene segmentation, frozen-ROI plateau detection, blank/black detection, repeated-scene hash detection, audio level/silence inspection, missing-narration detection on `offline_ambient`, graceful VLM/ASR unavailability.

### Phase 2 — Creative Critic & Policy
- Implement `policy.py`, `CreativeCritic` (13 dimensions), timestamped `CreativeWeakness` generation.
- **Tests:** structured rubric output, weak-hook detection, repetitive/frozen-scene detection, missing-narration audio issue, provenance separation, actionable (non-vague) corrections, policy outcome transitions.

### Phase 3 — Improvement Planner
- Implement minimal change-set planning, component ownership, dependency ordering, preservation of strengths.
- **Tests:** correct owner selection per weakness class, minimal invalidation set, factual issues routed to research/quality, verified claims untouched.

### Phase 4 — Revision Controller & Asset DAG
- Implement `asset_graph.py`, `revision_controller.py`, renderer/tts selective regeneration hooks.
- **Tests:** selective regeneration (change beat 2 → only beat 2 assets invalidated), iteration/budget limits, failure recovery without overwriting v1, no stale reuse, ReAct tool validation.

### Phase 5 — Version Evaluator
- Implement `VersionEvaluator` with delta reports, regression vetoes, low-confidence human-review routing, stopping conditions.
- **Tests:** improvement acceptance, factual-regression rejection, technical-regression rejection, negligible-delta stop, max-budget stop.

### Phase 6 — Creative Memory
- Implement `CreativeMemory` with 3 evidence tiers, lesson lifecycle, human correction, rollback, `PerformanceIntelligence` integration.
- **Tests:** persistence, history retrieval, internal-vs-audience separation, minimum sample thresholds, rollback, human correction audit trail.

### Phase 7 — API, CLI & End-to-End Demonstration
- Wire `/api/v1/creative/*` and CLI flags; run full regression suite + real end-to-end demonstration on `final.mp4`.
- **Required synthetic + real video dataset (generated deterministically in tests):**
  1. Static video with repetitive visuals.
  2. Weak/black opening.
  3. Missing narration (`offline_ambient` or silent track).
  4. Poor audio balance / clipping.
  5. Repeated scenes across beats.
  6. Good visual variety and storytelling progression.
  7. Misleading/unsupported statement (must be caught by Evidence Graph).
  8. Video that demonstrably improves after targeted revision (before/after comparison report).

### Acceptance Gate for 3.1 Completion
All 11 acceptance criteria from the specification must pass with real artifacts on disk: rendered v1 → actual file inspection → timestamped weaknesses → prioritized plan → selective v2 render → version comparison with regressions → persisted creative memory → `pending_human_approval` → 29/29 existing tests + all new tests green.

---

## Final Engineering Principle

**Generate → Inspect → Criticize → Understand → Plan → Revise → Compare → Learn.**

AgentOs must never blindly trust its first output — and must never confuse its own internal critic scores with proof that real TikTok viewers enjoyed the video.
