# EvaluationEngine (Post-Render Evaluation & Creative Subsystem)

**Source:** `app/agent/creative/`
**Primary entry point (Phase 2):** `await EvaluationEngine(settings).evaluate_video(video_path, profile_id=None, require_narration=False, work_dir=None, version=1) -> tuple[EvaluationReport, GateDecision]`
**CLI:** `python -m app.cli --evaluate-video <path> [--report-out <json>] [--evaluation-profile <id>] [--require-narration]`

## Responsibility

Inspect an actual rendered MP4 and produce a **12-dimension, evidence-backed `EvaluationReport`** (`schema_version="3.1.0"`), execute `evaluate_gate`, and save reproducible JSON. It runs offline by default and never auto-publishes or bypasses human approval.

## Runnable Phase 2 flow

```text
EvaluationContextBuilder (validate path + probe + load run artifacts)
  → VideoAnalyzer (FFmpeg/Pillow scenes, frozen ROI, blanks, repeats, audio, ASR, captions, optional VLM)
  → build_evidence_observations (typed EvidenceObservation records with validated timestamps)
  → EvaluationEngine.build_report (reuses CreativeCritic + EvidenceGraph + caption/ASR checks)
  → EvaluationReport (12 EvaluationFindings + CriticalFailures + TrackScores)
  → evaluate_gate → GateDecision → atomic JSON save
```

### 1. EvaluationContextBuilder (`context_builder.py`)

- Validates local regular files with supported extensions (`.mp4`, `.m4v`, `.mov`, `.mkv`, `.webm`, `.avi`); rejects remote URLs and non-video files.
- Probes the actual video via `VideoAnalyzer` (duration, resolution, fps, SHA-256, scene boundaries).
- Loads adjacent `lesson.json`/`script.json`, `storyboard.json`, `research_brief.json`, `quality_report_*.json`, `audience_assessment.json`, and `production_result.json` when present.
- Records missing metadata in `context.missing_information`; never invents script or narration text.

### 2. VideoAnalyzer (`video_analyzer.py`, `backends.py`)

- **Deterministic:** container probe, 96×170 frame sampling, center-ROI diff (`(14, 42, 82, 116)`) for frozen-tail detection, black/blank intervals, 16×16 keyframe correlation for repeated scenes, edge sharpness, FFmpeg `volumedetect`/`silencedetect` + WAV clipping/speech-band modulation.
- **ASR (when configured):** actually invokes `TranscriptionBackend.transcribe(wav)` on extracted 16 kHz mono audio; validates segment timestamps against video duration and drops invalid/hallucinated segments.
- **Captions:** checks word count (≤12), reading speed (≤20 chars/s and ≤200 wpm), bright-glyph safe-zone bbox on rendered `overlay_*.png` (or layout-rule fallback), speech presence in the caption window, and cross-scene timing drift. Paraphrased editorial captions are **not** penalized as mismatches on low verbatim overlap alone.
- **VLM (optional):** `OpenAIVisionBackend` describes keyframes; timestamps snap to submitted frames and scores clamp to `[0, 10]`.

### 3. Twelve dimensions & explicit states (`evaluator.py`, `contracts.py`)

Dimensions: `hook_strength`, `storytelling`, `narrative_coherence`, `emotional_engagement`, `visual_relevance`, `visual_variety`, `pacing`, `narration_quality`, `audio_quality`, `caption_quality`, `ending_effectiveness`, `factual_reliability`.

Each `EvaluationFinding` has an explicit `FindingState`:
- `evaluated` — score (0–10), explanation, evidence IDs, confidence, limitations, weaknesses.
- `insufficient_evidence` — `score=None`; required evidence missing (e.g., no VLM for `visual_relevance` / `emotional_engagement`, no speech/ASR for `narration_quality`, no brief for `factual_reliability`, no caption metadata for `caption_quality`).
- `not_evaluated` / `evaluation_error` — disabled or failed evaluation; never assigned an arbitrary score.

### 4. Quality gate (`gates.py`)

- **Auto-block (`blocked_by_quality_gate`):** deterministic technical failures (black opening ≥0.4s, missing/silent audio stream, missing required narration) and `EvidenceGraph`-verified unsupported claims.
- **No auto-block on AI assertions:** unverified factual/policy allegations request `factual_verification` (`needs_more_evidence`).
- **Creative criticisms:** supported weaknesses route to `improvement_required` (low-confidence major criticisms route to human review).
- **Incomplete clean runs:** `needs_more_evidence` — never misreported as `evaluation_passed`.
- **Pass:** `evaluation_passed` always keeps `publish_status="pending_human_approval"`.

### CLI exit codes

| Code | Decision state |
|---|---|
| `0` | `evaluation_passed` (still `pending_human_approval`) |
| `1` | `improvement_required` |
| `2` | `needs_more_evidence` or `pending_human_approval` |
| `3` | `blocked_by_quality_gate` |
| `4` | Invalid/missing/corrupt media or evaluation failure |

## Other creative subsystem modules (not wired into Phase 2 CLI)

- `ImprovementPlanner`, `AssetGraph`, `RevisionController` (ReAct selective regeneration into immutable `versions/v<n>/`), `VersionEvaluator` (regression vetoes), and `EvaluatorReliabilityMonitor` exist and are unit-tested, but autonomous revision loops, `IndependentAIAuditor`, `EvaluationMemory`, and FastAPI evaluation routes are **not implemented/enabled** in Phase 2.
