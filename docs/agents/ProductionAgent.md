# ProductionAgent

**Source:** `app/agent/production_agent.py` (services in `app/services/{image_generator,poster_renderer,tts,renderer}.py`, `app/agent/{art_director,verifier}.py`)
**Entry point:** `await ProductionAgent(settings).produce(lesson, work_dir, seed=None, illustrate_scenes=True, reuse_scene_images=None, reuse_scene_audio=None, reuse_segments=None, ...) -> ProductionResult`

## Responsibility

Render a `LessonPackage` into a 1080×1920 (9:16) TikTok MP4, cover poster, per-beat scene plates, and voiceover track — with support for **selective asset reuse** during revisions.

## Pipeline stages

1. **Cover poster:** `LessonArtDirector.direct` → `CinematicImageService.generate_base_plate` → `PosterRenderer.render_poster` → `QualityVerifier.verify` (`frames/layout_manifest.json`).
2. **Scene plates:** `LessonArtDirector.direct_scenes` → per-beat `frames/scene_{idx}.png` (cinematic grade + cover resize). Beats present in `reuse_scene_images` with existing files are copied/reused without provider calls.
3. **Voiceover (`TTSService`):**
   - Provider order: ElevenLabs (`eleven_multilingual_v2`) → OpenAI (`tts-1`) → `offline_ambient` (sine pad, **no speech**).
   - Speech providers normalize each beat to `-16 LUFS / -1.5 dB TP`, 24 kHz mono WAV (`scene_{idx}.wav`) + 0.45s pause; returns actual `scene_durations`.
   - `reuse` map skips synthesis for unchanged beats.
4. **Video (`VideoRenderer`):**
   - Renders RGBA overlay `overlay_{idx}.png` (header, scene counter, tag, caption, progress bar).
   - Encodes `segment_{idx}.mp4` with FFmpeg `zoompan` scaled across the full segment (`motion_profile="dynamic"`) or fixed `1.04` (`"static"`), with `"cut"` (default) or `"fade"` transitions.
   - Reuses `reuse_segments` when valid; concatenates segments and muxes `voiceover.wav` (`-c:v copy -c:a aac`).

## Image provider fallback

`CinematicImageService` tries OpenAI Images → Pollinations Flux (parses `Retry after Ns` within `image_total_budget_seconds`, default 105s) → procedural dojo-and-scroll fallback (`procedural:cinematic_fallback`).

## Outputs written to `work_dir`

`tiktok_lesson.png`, `visual_brief.json`, `scene_briefs.json`, `storyboard.json`, `frames/scene_*.png`, `frames/video/{overlay_*.png,segment_*.mp4,final.mp4}`, `scene_{idx}.wav`, `voiceover.wav`, `assets_manifest.json`, and `ProductionResult` (`publish_status="pending_human_approval"`).

## Known limitations

- Procedural fallback draws the same dojo-scroll composition for every prompt (only seed details vary), which can trigger repeated-scene flags when multiple beats fall back.
- Captions are static per-beat overlays (no word-by-word karaoke timing).
- Poster check failures are recorded in `ProductionResult.quality_checks` but do not block `pending_human_approval` status.
