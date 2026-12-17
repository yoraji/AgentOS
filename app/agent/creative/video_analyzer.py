import asyncio
import hashlib
import json
import math
import re
import statistics
import subprocess
import tempfile
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imageio_ffmpeg
from PIL import Image, ImageChops, ImageFilter, ImageStat

from app.agent.creative.backends import (
    OpenAITranscriptionBackend,
    OpenAIVisionBackend,
    TranscriptionBackend,
    VisionBackend,
)
from app.agent.creative.models import (
    AudioAnalysis,
    BlankInterval,
    CapabilityReport,
    CaptionCheck,
    CreativePolicy,
    FrameSample,
    FrozenInterval,
    RepeatedScenePair,
    SceneSegment,
    TranscriptResult,
    TranscriptSegment,
    VideoAnalysisReport,
)
from app.agent.creative.policy import load_policy
from app.config import Settings, get_settings

SMALL_W, SMALL_H = 96, 170
ROI_BOX = (14, 42, 82, 116)


def _mean_abs_diff(a: Image.Image, b: Image.Image) -> float:
    return ImageStat.Stat(ImageChops.difference(a, b)).mean[0]


def _thumbnail_similarity(a: Image.Image, b: Image.Image) -> float:
    ta = a.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    tb = b.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    pa = ta.tobytes()
    pb = tb.tobytes()
    mad = sum(abs(x - y) for x, y in zip(pa, pb)) / len(pa)
    ma = sum(pa) / len(pa)
    mb = sum(pb) / len(pb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(pa, pb))
    va = sum((x - ma) ** 2 for x in pa)
    vb = sum((y - mb) ** 2 for y in pb)
    corr = cov / math.sqrt(va * vb) if va > 1e-6 and vb > 1e-6 else (1.0 if mad < 2.0 else 0.0)
    sim = 0.5 * (1.0 - mad / 255.0) + 0.5 * max(0.0, corr)
    return round(max(0.0, min(1.0, sim)), 4)


class VideoAnalyzer:
    def __init__(
        self,
        settings: Settings | None = None,
        policy: CreativePolicy | None = None,
        vision_backend: VisionBackend | None = None,
        transcription_backend: TranscriptionBackend | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_policy(self.settings.creative_policy_path)
        self.ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        self.vision = vision_backend or OpenAIVisionBackend(self.settings)
        self.transcription = transcription_backend or OpenAITranscriptionBackend(self.settings)

    async def analyze(
        self,
        video_path: Path | str,
        work_dir: Path | None = None,
        sample_fps: float = 2.0,
        save_keyframes: bool = True,
    ) -> VideoAnalysisReport:
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        probe = self._probe(path)
        if probe["width"] <= 0 or probe["height"] <= 0:
            raise ValueError(f"Invalid or unsupported media (no decodable video stream): {path}")
        sha = self._sha256(path)
        video_id = path.parent.name if path.stem in ("final", "video") else path.stem
        frames, audio_pcm = await asyncio.gather(
            asyncio.to_thread(self._extract_samples, path, sample_fps),
            asyncio.to_thread(self._extract_audio_pcm, path),
        )
        if not frames:
            raise ValueError(f"No video frames could be decoded from {path}")

        duration = probe["duration"] or len(frames) / sample_fps
        dt = 1.0 / sample_fps
        storyboard_beats = self._load_storyboard_beats(path)
        boundaries = self._detect_boundaries(frames, dt, storyboard_beats)
        audio = self._analyze_audio(path, probe, audio_pcm)

        keyframe_dir = (work_dir or path.parent / "creative_analysis") / "keyframes"
        scenes = await asyncio.to_thread(
            self._build_scenes,
            path,
            frames,
            boundaries,
            duration,
            dt,
            storyboard_beats,
            keyframe_dir if save_keyframes else None,
        )
        frozen = self._detect_frozen(frames, scenes, dt)
        for scene in scenes:
            scene.frozen_seconds = round(
                sum(
                    min(scene.end_seconds, f.end_seconds) - max(scene.start_seconds, f.start_seconds)
                    for f in frozen
                    if f.scene_index == scene.scene_index
                ),
                2,
            )
        blanks = self._detect_blanks(frames, dt)
        repeated = self._detect_repeated(scenes, keyframe_dir if save_keyframes else None)

        opening_luma = round(statistics.mean(f.luma_mean for f in frames[: max(1, int(sample_fps))]), 2)
        opening_diff = round(statistics.mean(f.center_diff for f in frames[1 : max(2, int(sample_fps) + 1)]), 3)

        capabilities = [
            CapabilityReport(name="container_probe", available=True, detail=f"{probe['width']}x{probe['height']} @ {probe['fps']:.2f} fps"),
            CapabilityReport(name="roi_frame_analysis", available=True, detail=f"{len(frames)} frames sampled at {sample_fps} fps"),
            CapabilityReport(name="audio_signal_analysis", available=audio.has_audio_stream, detail=audio.narration_status),
        ]
        unavailable: list[str] = []

        interpretations = []
        context = f"Scenes: {[(s.scene_index, s.beat_type, s.narration[:80]) for s in scenes]}"
        if await self.vision.is_available():
            capabilities.append(CapabilityReport(name="vlm_scene_relevance", available=True, detail=self.vision.name))
            if save_keyframes:
                picks = [
                    (s.start_seconds + s.duration_seconds / 2, s.scene_index, Path(s.keyframe_path))
                    for s in scenes
                    if s.keyframe_path and Path(s.keyframe_path).exists()
                ]
                try:
                    interpretations = await self.vision.describe_frames(picks, context)
                except Exception as exc:
                    unavailable.append(f"vlm_error:{type(exc).__name__}")
        else:
            capabilities.append(CapabilityReport(name="vlm_scene_relevance", available=False, detail="No vision model configured/verified"))
            unavailable.append("vlm_scene_relevance_unavailable")

        transcript: TranscriptResult | None = None
        if audio.has_audio_stream and await self.transcription.is_available():
            try:
                transcript = await self._transcribe_audio(path, duration)
                capabilities.append(
                    CapabilityReport(
                        name="asr_transcription",
                        available=True,
                        detail=f"{self.transcription.name}: {len(transcript.segments)} segments, {len(transcript.text.split())} words",
                    )
                )
            except Exception as exc:
                capabilities.append(
                    CapabilityReport(name="asr_transcription", available=False, detail=f"ASR failed: {type(exc).__name__}")
                )
                unavailable.append(f"asr_error:{type(exc).__name__}")
        else:
            capabilities.append(
                CapabilityReport(
                    name="asr_transcription",
                    available=False,
                    detail="No ASR backend configured/verified" if audio.has_audio_stream else "No audio stream",
                )
            )
            if audio.has_audio_stream:
                unavailable.append("asr_transcription_unavailable")

        captions = self._check_captions(path, scenes, transcript)
        if not captions:
            unavailable.append("caption_metadata_unavailable")

        return VideoAnalysisReport(
            analysis_id=f"ana-{sha[:12]}",
            video_id=video_id,
            video_path=str(path.resolve()),
            duration_seconds=round(duration, 3),
            width=probe["width"],
            height=probe["height"],
            fps=probe["fps"],
            video_codec=probe["video_codec"],
            audio_codec=probe["audio_codec"],
            file_size_bytes=path.stat().st_size,
            sha256=sha,
            capabilities=capabilities,
            capabilities_unavailable=unavailable,
            frames_sampled=len(frames),
            scenes=scenes,
            frozen_intervals=frozen,
            blank_intervals=blanks,
            repeated_scenes=repeated,
            opening_luma=opening_luma,
            opening_center_diff=opening_diff,
            audio=audio,
            transcript=transcript,
            captions=captions,
            frame_interpretations=interpretations,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    async def _transcribe_audio(self, video_path: Path, duration: float) -> TranscriptResult:
        with tempfile.TemporaryDirectory(prefix="agentos_asr_") as tmp:
            wav_path = Path(tmp) / "audio.wav"
            proc = await asyncio.create_subprocess_exec(
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"Audio extraction for ASR failed: {stderr.decode('utf-8', errors='replace')[:200]}")
            raw = await self.transcription.transcribe(wav_path)

        if not isinstance(raw, dict):
            raise ValueError("Transcription backend returned a non-object payload")
        text = str(raw.get("text") or "").strip()
        segments: list[TranscriptSegment] = []
        dropped = 0
        for item in raw.get("segments") or []:
            if not isinstance(item, dict):
                dropped += 1
                continue
            try:
                start = float(item.get("start", 0.0))
                end = float(item.get("end", start))
            except (TypeError, ValueError):
                dropped += 1
                continue
            seg_text = str(item.get("text") or "").strip()
            if not seg_text or not (math.isfinite(start) and math.isfinite(end)):
                dropped += 1
                continue
            if start < 0.0 or end < start or start > duration + 0.5 or end > duration + 0.5:
                dropped += 1
                continue
            end = min(end, round(duration, 3))
            conf = item.get("confidence")
            if conf is None and isinstance(item.get("avg_logprob"), (int, float)):
                conf = round(max(0.0, min(1.0, math.exp(float(item["avg_logprob"])))), 4)
            elif isinstance(conf, (int, float)):
                conf = round(max(0.0, min(1.0, float(conf))), 4)
            else:
                conf = None
            segments.append(
                TranscriptSegment(
                    start_seconds=round(start, 3),
                    end_seconds=round(end, 3),
                    text=seg_text,
                    confidence=conf,
                )
            )
        return TranscriptResult(
            text=text or " ".join(s.text for s in segments),
            segments=segments,
            language=str(raw["language"])[:30] if raw.get("language") else None,
            provider=self.transcription.name,
            dropped_segments=dropped,
        )

    def _check_captions(
        self, video_path: Path, scenes: list[SceneSegment], transcript: TranscriptResult | None
    ) -> list[CaptionCheck]:
        checks: list[CaptionCheck] = []
        run_dir = video_path.parent
        for scene in scenes:
            caption = scene.caption.strip()
            if not caption:
                continue
            dur = max(0.1, scene.end_seconds - scene.start_seconds)
            words = caption.split()
            word_count = len(words)
            char_count = len(caption)
            wpm = round(word_count / dur * 60.0, 1)
            cps = round(char_count / dur, 2)
            reading_ok = cps <= 20.0 and wpm <= 200.0
            length_ok = word_count <= 12
            safe_ok, safe_src = self._check_caption_safe_zone(run_dir, scene.scene_index)
            issues: list[str] = []
            if not length_ok:
                issues.append("caption_exceeds_12_words")
            if not reading_ok:
                issues.append(f"caption_reading_speed_exceeded ({cps:.1f} cps, {wpm:.0f} wpm)")
            if safe_ok is False:
                issues.append("caption_outside_tiktok_safe_zone")

            overlap: float | None = None
            full_overlap: float | None = None
            speech_in_window: float | None = None
            if transcript and transcript.segments:
                cap_tokens = {t for t in re.findall(r"[a-z0-9]+", caption.lower()) if len(t) > 1}
                all_sp_tokens = set(re.findall(r"[a-z0-9]+", transcript.text.lower()))
                speech_in_window = round(
                    sum(
                        max(0.0, min(s.end_seconds, scene.end_seconds) - max(s.start_seconds, scene.start_seconds))
                        for s in transcript.segments
                    ),
                    3,
                )
                spoken = " ".join(
                    s.text for s in transcript.segments
                    if s.end_seconds > scene.start_seconds and s.start_seconds < scene.end_seconds
                )
                sp_tokens = set(re.findall(r"[a-z0-9]+", spoken.lower()))
                if cap_tokens:
                    overlap = round(len(cap_tokens & sp_tokens) / len(cap_tokens), 4) if sp_tokens else 0.0
                    full_overlap = round(len(cap_tokens & all_sp_tokens) / len(cap_tokens), 4) if all_sp_tokens else 0.0
                    has_real_speech = len(all_sp_tokens) >= 5
                    if has_real_speech and speech_in_window < 0.3 and dur >= 1.5:
                        issues.append("no_speech_in_caption_window")
                    elif has_real_speech and overlap == 0.0 and full_overlap >= 0.6:
                        issues.append(f"caption_timing_drift (matches other scenes at {full_overlap:.2f})")

            checks.append(
                CaptionCheck(
                    scene_index=scene.scene_index,
                    start_seconds=scene.start_seconds,
                    end_seconds=scene.end_seconds,
                    text=caption,
                    word_count=word_count,
                    char_count=char_count,
                    words_per_minute=wpm,
                    chars_per_second=cps,
                    reading_speed_ok=reading_ok,
                    length_ok=length_ok,
                    safe_zone_ok=safe_ok,
                    safe_zone_source=safe_src,
                    transcript_overlap=overlap,
                    full_transcript_overlap=full_overlap,
                    speech_in_window_seconds=speech_in_window,
                    issues=issues,
                )
            )
        return checks

    def _check_caption_safe_zone(self, run_dir: Path, scene_index: int) -> tuple[bool | None, str]:
        for candidate in (
            run_dir / "frames" / "video" / f"overlay_{scene_index}.png",
            run_dir / "frames" / f"overlay_{scene_index}.png",
        ):
            if candidate.exists():
                try:
                    with Image.open(candidate) as img:
                        rgba = img.convert("RGBA")
                        band_top, band_bottom = 1240, min(1510, rgba.height)
                        band = rgba.crop((0, band_top, rgba.width, band_bottom))
                        px = band.load()
                        xs: list[int] = []
                        ys: list[int] = []
                        for y in range(band.height):
                            for x in range(band.width):
                                r, g, b, alpha = px[x, y]
                                if alpha > 200 and r > 175 and g > 175 and b > 175:
                                    xs.append(x)
                                    ys.append(y + band_top)
                    if not xs:
                        return self._layout_safe_zone_fallback()
                    s = self.settings
                    ok = (
                        min(xs) >= s.tiktok_safe_left - 2
                        and max(xs) + 1 <= s.tiktok_safe_right + 2
                        and min(ys) >= s.tiktok_safe_top
                        and max(ys) + 1 <= s.tiktok_safe_bottom + 2
                    )
                    return ok, "rendered_overlay_png"
                except Exception:
                    return None, "overlay_read_error"
        return self._layout_safe_zone_fallback()

    def _layout_safe_zone_fallback(self) -> tuple[bool, str]:
        s = self.settings
        layout_ok = (
            s.tiktok_safe_left >= 0
            and s.tiktok_safe_right <= s.video_width
            and 1518 + 5 <= s.tiktok_safe_bottom
            and 1276 >= s.tiktok_safe_top
        )
        return layout_ok, "renderer_layout_rules"

    def _probe(self, path: Path) -> dict[str, Any]:
        proc = subprocess.run([self.ffmpeg_bin, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
        text = proc.stderr
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):([0-9.]+)", text)
        duration = 0.0
        if dur_match:
            h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
            duration = h * 3600 + m * 60 + s

        v_match = re.search(r"Video:\s*([a-zA-Z0-9_]+)[^\n]*?(\d{2,5})x(\d{2,5})[^\n]*?([0-9.]+)\s*fps", text)
        width = int(v_match.group(2)) if v_match else 0
        height = int(v_match.group(3)) if v_match else 0
        fps = float(v_match.group(4)) if v_match else 0.0
        v_codec = v_match.group(1) if v_match else "unknown"

        a_match = re.search(r"Audio:\s*([a-zA-Z0-9_]+)[^\n]*?(\d+)\s*Hz,\s*([a-z0-9.]+)", text)
        return {
            "duration": duration,
            "width": width,
            "height": height,
            "fps": fps,
            "video_codec": v_codec,
            "audio_codec": a_match.group(1) if a_match else None,
            "audio_rate": int(a_match.group(2)) if a_match else 0,
            "audio_channels": a_match.group(3) if a_match else None,
        }

    def _extract_samples(self, path: Path, sample_fps: float) -> list:
        proc = subprocess.run(
            [
                self.ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-i", str(path),
                "-vf", f"fps={sample_fps},scale={SMALL_W}:{SMALL_H}",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            capture_output=True,
            check=True,
        )
        raw = proc.stdout
        frame_size = SMALL_W * SMALL_H * 3
        dt = 1.0 / sample_fps
        samples = []
        prev_roi: Image.Image | None = None
        prev_full: Image.Image | None = None
        for idx, offset in enumerate(range(0, len(raw) - frame_size + 1, frame_size)):
            img = Image.frombytes("RGB", (SMALL_W, SMALL_H), raw[offset : offset + frame_size])
            gray = img.convert("L")
            roi = gray.crop(ROI_BOX)
            stats = ImageStat.Stat(gray)
            center_diff = _mean_abs_diff(roi, prev_roi) if prev_roi is not None else 0.0
            full_diff = _mean_abs_diff(gray, prev_full) if prev_full is not None else 0.0
            samples.append(
                FrameSample(
                    timestamp=round(idx * dt, 3),
                    luma_mean=round(stats.mean[0], 2),
                    luma_std=round(stats.stddev[0], 2),
                    center_diff=round(center_diff, 3),
                    full_diff=round(full_diff, 3),
                )
            )
            prev_roi = roi
            prev_full = gray
        return samples

    def _detect_boundaries(self, frames: list, dt: float, storyboard_beats: list[dict[str, Any]] | None = None) -> list[float]:
        boundaries = [0.0]
        if len(frames) >= 4:
            i = 1
            while i < len(frames) - 1:
                f = frames[i]
                neighbor_lumas = [frames[j].luma_mean for j in range(max(0, i - 5), min(len(frames), i + 6)) if j != i]
                local_luma = statistics.median(neighbor_lumas) if neighbor_lumas else f.luma_mean
                is_fade_dip = local_luma > 25.0 and f.luma_mean < 0.60 * local_luma
                is_hard_cut = f.full_diff >= 22.0 and i > 1
                if is_fade_dip or is_hard_cut:
                    start_i = i
                    while i + 1 < len(frames) - 1 and (
                        frames[i + 1].full_diff >= 14.0
                        or (local_luma > 25.0 and frames[i + 1].luma_mean < 0.75 * local_luma)
                    ):
                        i += 1
                    boundary_t = frames[(start_i + i) // 2].timestamp + dt / 2
                    if boundary_t - boundaries[-1] >= 0.8:
                        boundaries.append(round(boundary_t, 3))
                i += 1

        if storyboard_beats:
            total = 0.0
            expected: list[float] = []
            for beat in storyboard_beats[:-1]:
                total += float(beat.get("duration_seconds") or 0.0)
                if total > 0.0:
                    expected.append(total)
            if len(storyboard_beats) == 1:
                boundaries = [0.0]
            elif expected and len(expected) + 1 == len(storyboard_beats) and expected[-1] < frames[-1].timestamp + dt:
                aligned = list(boundaries)
                for target in expected:
                    if target - aligned[-1] < 0.8:
                        continue
                    nearby = [b for b in aligned[1:] if abs(b - target) <= 0.6]
                    if nearby:
                        continue
                    snap = min((f.timestamp + dt / 2 for f in frames[1:] if f.full_diff >= 22.0), key=lambda t: abs(t - target), default=None)
                    chosen = snap if snap is not None and abs(snap - target) <= 0.6 else target
                    if chosen - aligned[-1] >= 0.8:
                        aligned.append(round(chosen, 3))
                boundaries = sorted(aligned)
        return boundaries

    def _load_storyboard_beats(self, video_path: Path) -> list[dict[str, Any]]:
        for candidate in (video_path.parent / "storyboard.json", video_path.parent / "lesson.json"):
            if candidate.exists():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    if "scenes" in data:
                        return data["scenes"]
                    if "beats" in data:
                        return [
                            {
                                "scene_type": b.get("beat_type"),
                                "caption": b.get("caption", ""),
                                "narration": b.get("narration", ""),
                                "duration_seconds": b.get("duration_seconds", 0.0),
                            }
                            for b in data["beats"]
                        ]
                except Exception:
                    continue
        return []

    def _build_scenes(
        self,
        video_path: Path,
        frames: list,
        boundaries: list[float],
        duration: float,
        dt: float,
        storyboard_beats: list[dict[str, Any]],
        keyframe_dir: Path | None,
    ) -> list[SceneSegment]:
        ends = boundaries[1:] + [round(duration, 3)]
        scenes: list[SceneSegment] = []
        if keyframe_dir:
            keyframe_dir.mkdir(parents=True, exist_ok=True)

        for idx, (start, end) in enumerate(zip(boundaries, ends)):
            if end - start < 0.2:
                continue
            members = [f for f in frames if start <= f.timestamp < end]
            beat = storyboard_beats[idx] if idx < len(storyboard_beats) else {}
            mid_t = round(start + (end - start) * 0.45, 3)
            keyframe_path: str | None = None
            sharpness: float | None = None
            if keyframe_dir:
                kf = keyframe_dir / f"scene_{idx:02d}_{mid_t:.2f}s.jpg"
                self._extract_keyframe(video_path, mid_t, kf)
                if kf.exists():
                    keyframe_path = str(kf.resolve())
                    sharpness = self._measure_sharpness(kf)

            motion_diffs = [f.center_diff for f in members[1:]] or [0.0]
            scenes.append(
                SceneSegment(
                    scene_index=len(scenes),
                    beat_id=f"beat_{len(scenes):02d}",
                    beat_type=str(beat.get("scene_type") or "unknown"),
                    start_seconds=round(start, 3),
                    end_seconds=round(end, 3),
                    duration_seconds=round(end - start, 3),
                    caption=str(beat.get("caption") or ""),
                    narration=str(beat.get("narration") or ""),
                    mean_center_diff=round(statistics.mean(motion_diffs), 3),
                    keyframe_path=keyframe_path,
                    sharpness_score=sharpness,
                )
            )
        return scenes

    def _extract_keyframe(self, video_path: Path, timestamp: float, out_path: Path) -> None:
        subprocess.run(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{timestamp:.3f}", "-i", str(video_path),
                "-frames:v", "1", "-q:v", "3", str(out_path),
            ],
            check=False,
        )

    @staticmethod
    def _measure_sharpness(image_path: Path) -> float:
        with Image.open(image_path) as img:
            gray = img.convert("L").resize((180, 320), Image.Resampling.BILINEAR)
            edges = gray.filter(ImageFilter.FIND_EDGES)
            return round(ImageStat.Stat(edges).mean[0], 3)

    def _detect_frozen(self, frames: list, scenes: list[SceneSegment], dt: float) -> list[FrozenInterval]:
        intervals: list[FrozenInterval] = []
        run_start: int | None = None
        for i in range(1, len(frames) + 1):
            is_static = i < len(frames) and frames[i].center_diff <= self.policy.static_diff_threshold
            if is_static and run_start is None:
                run_start = i - 1
            elif not is_static and run_start is not None:
                start_t = frames[run_start].timestamp
                end_t = frames[i - 1].timestamp + dt
                dur = end_t - start_t
                if dur >= self.policy.static_min_seconds:
                    mid = (start_t + end_t) / 2
                    scene_idx = next(
                        (s.scene_index for s in scenes if s.start_seconds <= mid < s.end_seconds),
                        None,
                    )
                    intervals.append(
                        FrozenInterval(
                            start_seconds=round(start_t, 3),
                            end_seconds=round(end_t, 3),
                            duration_seconds=round(dur, 3),
                            scene_index=scene_idx,
                        )
                    )
                run_start = None
        return intervals

    def _detect_blanks(self, frames: list, dt: float) -> list[BlankInterval]:
        intervals: list[BlankInterval] = []
        run_start: int | None = None
        run_kind: str | None = None
        for i, f in enumerate(frames + [None]):
            kind = None
            if f is not None:
                if f.luma_mean < 12.0:
                    kind = "black"
                elif f.luma_std < 1.5:
                    kind = "blank"
            if kind is not None and run_start is None:
                run_start = i
                run_kind = kind
            elif kind != run_kind and run_start is not None:
                start_t = frames[run_start].timestamp
                end_t = frames[i - 1].timestamp + dt
                if end_t - start_t >= 0.4:
                    intervals.append(
                        BlankInterval(
                            start_seconds=round(start_t, 3),
                            end_seconds=round(end_t, 3),
                            duration_seconds=round(end_t - start_t, 3),
                            kind=run_kind or "blank",
                        )
                    )
                run_start = i if kind is not None else None
                run_kind = kind
        return intervals

    def _detect_repeated(self, scenes: list[SceneSegment], keyframe_dir: Path | None) -> list[RepeatedScenePair]:
        if not keyframe_dir:
            return []
        thumbs: dict[int, Image.Image] = {}
        for scene in scenes:
            if scene.keyframe_path and Path(scene.keyframe_path).exists():
                with Image.open(scene.keyframe_path) as img:
                    small = img.convert("L").resize((SMALL_W, SMALL_H), Image.Resampling.BILINEAR).crop(ROI_BOX)
                    thumbs[scene.scene_index] = small.copy()
        pairs: list[RepeatedScenePair] = []
        indices = sorted(thumbs)
        for pos, a in enumerate(indices):
            for b in indices[pos + 1 :]:
                sim = _thumbnail_similarity(thumbs[a], thumbs[b])
                if sim >= self.policy.repeated_scene_similarity:
                    pairs.append(RepeatedScenePair(scene_a=a, scene_b=b, similarity=sim))
                    scenes[b].is_repetitive_of.append(a)
        return pairs

    def _extract_audio_pcm(self, path: Path) -> bytes | None:
        probe = self._probe(path)
        if not probe["audio_codec"]:
            return None
        proc = subprocess.run(
            [
                self.ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-i", str(path), "-vn", "-ac", "1", "-ar", "8000",
                "-f", "s16le", "-",
            ],
            capture_output=True,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else None

    def _analyze_audio(self, path: Path, probe: dict[str, Any], pcm: bytes | None) -> AudioAnalysis:
        if not probe["audio_codec"] or pcm is None:
            return AudioAnalysis(
                has_audio_stream=False,
                duration_seconds=probe["duration"],
                narration_status="no_audio_stream",
                details="Video contains no decodable audio stream.",
            )

        vol = subprocess.run(
            [
                self.ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(path),
                "-vn", "-af", "volumedetect,silencedetect=noise=-35dB:d=0.8",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
        )
        stderr = vol.stderr
        mean_m = re.search(r"mean_volume:\s*(-?[0-9.]+|-inf)\s*dB", stderr)
        max_m = re.search(r"max_volume:\s*(-?[0-9.]+|-inf)\s*dB", stderr)
        mean_db = float(mean_m.group(1)) if mean_m and mean_m.group(1) != "-inf" else -91.0
        max_db = float(max_m.group(1)) if max_m and max_m.group(1) != "-inf" else -91.0

        silences: list[tuple[float, float]] = []
        cur_start: float | None = None
        for line in stderr.splitlines():
            sm = re.search(r"silence_start:\s*([0-9.]+)", line)
            em = re.search(r"silence_end:\s*([0-9.]+)", line)
            if sm:
                cur_start = float(sm.group(1))
            elif em and cur_start is not None:
                silences.append((round(cur_start, 3), round(float(em.group(1)), 3)))
                cur_start = None
        if cur_start is not None and probe["duration"] > cur_start:
            silences.append((round(cur_start, 3), round(probe["duration"], 3)))

        samples = array("h")
        samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
        n = len(samples)
        if n == 0:
            return AudioAnalysis(has_audio_stream=True, duration_seconds=probe["duration"], narration_status="silent")

        clipping = sum(1 for s in samples if abs(s) >= 32500) / n
        rms_total = math.sqrt(sum(s * s for s in samples[::4]) / max(1, len(samples[::4]))) / 32768.0

        low_sq = 0.0
        band_sq = 0.0
        prev = samples[0]
        window_rms: list[float] = []
        win_size = 400
        for start in range(0, n - 32, 8):
            acc_low = 0.0
            acc_band = 0.0
            for j in range(start, min(n - 1, start + 32), 4):
                s = samples[j]
                low = (samples[j - 1] + s + samples[j + 1]) / 3.0
                band = (s - prev) * 0.5
                prev = s
                acc_low += low * low
                acc_band += band * band
            low_sq += acc_low
            band_sq += acc_band
        for w_start in range(0, n - win_size + 1, win_size):
            chunk = samples[w_start : w_start + win_size : 4]
            wr = math.sqrt(sum(c * c for c in chunk) / max(1, len(chunk))) / 32768.0
            window_rms.append(wr)

        speech_ratio = math.sqrt(band_sq) / (math.sqrt(low_sq) + math.sqrt(band_sq) + 1e-9)
        active_rms = [r for r in window_rms if r > 0.004]
        modulation = (statistics.pstdev(active_rms) / statistics.mean(active_rms)) if len(active_rms) >= 4 and statistics.mean(active_rms) > 0 else 0.0

        speech_detected = bool(rms_total > 0.008 and speech_ratio >= 0.20 and modulation >= 0.22)
        if max_db < -45.0 or rms_total < 0.0015:
            status = "silent"
        elif speech_detected:
            status = "speech_detected"
        else:
            status = "ambient_pad_only"

        return AudioAnalysis(
            has_audio_stream=True,
            duration_seconds=round(n / 8000.0, 3),
            mean_volume_db=mean_db,
            max_volume_db=max_db,
            clipping_ratio=round(clipping, 5),
            silence_intervals=silences,
            speech_band_ratio=round(speech_ratio, 4),
            envelope_modulation=round(modulation, 4),
            speech_detected=speech_detected,
            narration_status=status,
            details=(
                f"mean={mean_db} dB, max={max_db} dB, band_ratio={speech_ratio:.3f}, "
                f"modulation={modulation:.3f}, clipping={clipping:.4f}"
            ),
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
