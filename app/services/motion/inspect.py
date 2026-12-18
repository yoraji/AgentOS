"""Offline reel inspector: no LLM, no network. Bundled FFmpeg + Pillow + the reel's own timeline.

Reads a rendered reel (reel.mp4, timeline.json, reel_spec.json, work/narration.wav) and measures:
scene changes, visual composition, narration & audio, subtitle sync, pacing, transitions,
narrative coherence and emotional progression. Writes ``inspection/report.html`` and
``inspection/inspection.json`` next to the reel.

    .venv-win\\Scripts\\python.exe -m app.services.motion.inspect output\\<run>        # one run
    .venv-win\\Scripts\\python.exe -m app.services.motion.inspect --latest             # newest reel

Narrative and emotion scores are transparent heuristics (word lists, overlap, signal levels),
not model judgments; the report says so next to each one.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import statistics
import subprocess
import sys
import wave
from array import array
from dataclasses import asdict, dataclass, field
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageFilter, ImageStat

from app.services.motion.captions import group_captions
from app.services.motion.arc import (
    HOOK_MAX_SECONDS, HOOK_MAX_WORDS, HOOK_MIN_SECONDS, HOOK_MIN_WORDS, MAX_WPM, MIN_WPM, STAGES, default_stages,
)

# Mirrors app/services/motion/scenes.py; kept local so inspection never imports the renderer.
WIPE_OUT = 0.16
WIPE_IN = 0.26
CAPTION_BAND = (1300, 1580)  # caption row band (CAPTION_Y = 1440) at 1080x1920
SAMPLE_FPS = 10
AUDIO_RATE = 16000
HOP = 0.02  # 20 ms envelope

STOP = set("""a an the and or but if then so of to in on at by for with from as is are was were be been being
it its this that these those there here you your yours we our us i me my they them their he she his her what which
who whom how why when where do does did done can could will would should may might must not no yes just than
too very more most less one two into out up down over about after before again all any each few other some such
only own same also has have had having am get got let lets s t""".split())

HIGH_AROUSAL = set("""never always stop wrong lie lying shock shocking secret quietly suddenly vanished danger destroy
destroys broken break fail fails failure fear panic crazy insane massive huge brutal fight war kill killing myth myths
truth actually really instantly exploding explode urgent warning trap hidden proof proves""".split())
POSITIVE = set("""better best easy easier simple win wins works work grow growth calm clear focus focused learn
learning strong stronger free freedom success smart improve improves helps help power powerful master understand
discover love good great boost""".split())
NEGATIVE = set("""wrong lie lying fail fails failure bad worse worst fear stress exhaustion exhausted residue lost lose
losing waste wasted vanished problem trap tired distract distracted distraction intrusions anxiety myth broken hard""".split())


@dataclass
class SceneReport:
    index: int
    kind: str
    stage: str
    headline: str
    narration: str
    start: float
    end: float
    duration: float
    words: int
    words_per_second: float
    wpm: float
    speech_seconds: float
    speech_ratio: float
    loudness_db: float
    brightness: float
    contrast: float
    saturation: float
    warmth: float
    sharpness: float
    motion: float
    focus_x: float
    focus_y: float
    caption_clear: bool
    arousal: float
    valence: float
    topic_overlap: float
    link_to_previous: float
    keyframes: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class TransitionReport:
    index: int
    time: float
    detected_cut: float | None
    cut_offset_ms: float | None
    wipe_seconds: float
    peak_change: float
    voice_gap_ms: float
    voice_bleeds: bool
    loudness_jump_db: float
    strip: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class SyncReport:
    words: int
    voiced_at_start_ratio: float
    onset_offsets_ms: list[float]
    median_offset_ms: float | None
    worst_offset_ms: float | None
    hidden_words: list[str]
    short_chunks: list[str]
    flags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------- media helpers

def _ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str]) -> bytes:
    return subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", *args],
                          check=True, capture_output=True).stdout


def _duration(path: Path) -> float:
    err = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


def _gray_frames(path: Path, w: int = 54, h: int = 96) -> list[bytes]:
    raw = _run(["-i", str(path), "-vf", f"fps={SAMPLE_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    n = w * h
    return [raw[i:i + n] for i in range(0, len(raw) - n + 1, n)]


def _pcm(path: Path) -> array:
    samples = array("h")
    samples.frombytes(_run(["-i", str(path), "-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "s16le", "-"]))
    return samples


def _envelope(samples: array) -> list[float]:
    """RMS per HOP window, in dBFS."""
    step = int(AUDIO_RATE * HOP)
    out = []
    for i in range(0, len(samples), step):
        chunk = samples[i:i + step]
        if not chunk:
            break
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
        out.append(20 * math.log10(max(rms, 1) / 32768))
    return out


def _window(env: list[float], a: float, b: float) -> list[float]:
    return env[max(0, int(a / HOP)):max(0, int(b / HOP))]


def _mean_db(values: list[float]) -> float:
    if not values:
        return -90.0
    power = sum(10 ** (v / 10) for v in values) / len(values)
    return round(10 * math.log10(max(power, 1e-9)), 1)


def _frame_at(video: Path, t: float, out: Path, width: int = 270) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(["-y", "-ss", f"{max(0.0, t):.3f}", "-i", str(video), "-frames:v", "1",
          "-vf", f"scale={width}:-2", "-q:v", "3", str(out)])
    return out


def _composition(image_path: Path) -> dict[str, float]:
    img = Image.open(image_path).convert("RGB")
    gray = img.convert("L")
    hsv = img.convert("HSV")
    r, g, b = ImageStat.Stat(img).mean
    edges = gray.filter(ImageFilter.FIND_EDGES)
    w, h = edges.size
    px = edges.load()
    total = sx = sy = 0.0
    for y in range(1, h - 1, 2):
        for x in range(1, w - 1, 2):
            v = px[x, y]
            total += v
            sx += v * x
            sy += v * y
    return {
        "brightness": round(ImageStat.Stat(gray).mean[0] / 255, 3),
        "contrast": round(ImageStat.Stat(gray).stddev[0] / 128, 3),
        "saturation": round(ImageStat.Stat(hsv).mean[1] / 255, 3),
        "warmth": round((r - b) / 255, 3),
        "sharpness": round(ImageStat.Stat(edges).mean[0], 2),
        "focus_x": round(sx / total / w, 3) if total else 0.5,
        "focus_y": round(sy / total / h, 3) if total else 0.5,
    }


def _caption_band_clear(image_path: Path) -> bool:
    """True when caption text stands out: its brightest pixels sit well above the band's background.

    Captions are white/accent with a dark stroke, so the 97th-percentile luminance is the text and the
    median is the background behind it. An empty band (between sentences) counts as clear.
    """
    img = Image.open(image_path).convert("L")
    scale = img.height / 1920
    band = img.crop((0, int(CAPTION_BAND[0] * scale), img.width, int(CAPTION_BAND[1] * scale)))
    hist = band.histogram()
    total = sum(hist)

    def pct(p: float) -> int:
        acc = 0
        for value, count in enumerate(hist):
            acc += count
            if acc >= total * p:
                return value
        return 255

    text, background = pct(0.97), pct(0.5)
    return text < 140 or text - background > 90


# ---------------------------------------------------------------------------- text helpers

def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9']+", text.lower()) if t not in STOP and len(t) > 2]


def _overlap(a: set[str], b: set[str]) -> float:
    return round(len(a & b) / len(a | b), 3) if a and b else 0.0


def _stem(words: list[str]) -> set[str]:
    return {w[:5] for w in words}


def _language_emotion(text: str) -> tuple[float, float]:
    raw = re.findall(r"[a-z']+", text.lower())
    if not raw:
        return 0.0, 0.0
    hits = sum(w in HIGH_AROUSAL for w in raw)
    arousal = min(1.0, hits / len(raw) * 6 + text.count("!") * 0.15 + text.count("?") * 0.1
                  + (0.15 if re.search(r"\b\d+\b", text) else 0))
    pos = sum(w in POSITIVE for w in raw)
    neg = sum(w in NEGATIVE for w in raw)
    valence = (pos - neg) / max(1, pos + neg)
    return round(arousal, 3), round(valence, 3)


# ---------------------------------------------------------------------------- analysis

def _detect_cuts(frames: list[bytes]) -> list[float]:
    diffs = [0.0] + [sum(abs(x - y) for x, y in zip(a, b)) / len(a) for a, b in zip(frames, frames[1:])]
    return diffs


def _speech_mask(env: list[float]) -> tuple[list[bool], float]:
    floor = sorted(env)[len(env) // 10] if env else -90
    threshold = max(floor + 12, -48.0)
    return [v > threshold for v in env], threshold


def _onsets(mask: list[bool], min_gap: float = 0.08) -> list[float]:
    out, silent = [], 0
    for i, voiced in enumerate(mask):
        if voiced and silent * HOP >= min_gap:
            out.append(i * HOP)
        silent = 0 if voiced else silent + 1
    return out


def _hook_pace_applies(words: int) -> bool:
    """The hook also keeps 140-160 wpm whenever that pace still fits in 3-5 seconds (about 7-13 words)."""
    return words * 60 / MAX_WPM <= HOOK_MAX_SECONDS and words * 60 / MIN_WPM >= HOOK_MIN_SECONDS


def inspect_reel(reel_dir: Path) -> dict:
    video = reel_dir / "reel.mp4"
    timeline = json.loads((reel_dir / "timeline.json").read_text(encoding="utf-8"))
    spec_path = reel_dir / "reel_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {"scenes": []}
    out = reel_dir / "inspection"
    (out / "frames").mkdir(parents=True, exist_ok=True)

    duration = _duration(video)
    frames = _gray_frames(video)
    diffs = _detect_cuts(frames)
    mix_env = _envelope(_pcm(video))
    narration_wav = reel_dir / "work" / "narration.wav"
    voice_env = _envelope(_pcm(narration_wav)) if narration_wav.exists() else mix_env
    voice_mask, voice_threshold = _speech_mask(voice_env)

    topic_words = _stem(_tokens(f"{spec.get('title', '')} {spec.get('topic', '')}"))
    scenes: list[SceneReport] = []
    prev_tokens: set[str] = set()
    spec_scenes = spec.get("scenes", [])
    fallback = default_stages(len(timeline))
    stage_of = [(spec_scenes[i].get("stage") if i < len(spec_scenes) else None) or seg.get("stage") or fallback[i]
                for i, seg in enumerate(timeline)]
    for i, seg in enumerate(timeline):
        s_spec = spec["scenes"][i] if i < len(spec.get("scenes", [])) else {}
        narration = s_spec.get("narration") or " ".join(w[0] for w in seg["words"])
        start, end = seg["start"], seg["end"]
        dur = max(0.01, end - start)
        keys = []
        for label, t in (("in", start + WIPE_IN + 0.1), ("mid", (start + end) / 2), ("out", end - WIPE_OUT - 0.05)):
            keys.append(_frame_at(video, min(t, duration - 0.05), out / "frames" / f"s{i}_{label}.jpg"))
        comp = _composition(keys[1])
        speech = sum(_window([float(v) for v in voice_mask], start, end)) * HOP
        motion_vals = diffs[int((start + WIPE_IN) * SAMPLE_FPS):int((end - WIPE_OUT) * SAMPLE_FPS)]
        toks = _tokens(narration + " " + s_spec.get("headline", ""))
        stems = _stem(toks)
        arousal, valence = _language_emotion(narration)
        report = SceneReport(
            index=i, kind=seg["kind"], stage=stage_of[i], headline=s_spec.get("headline", ""), narration=narration,
            start=start, end=end, duration=round(dur, 2), words=len(seg["words"]),
            words_per_second=round(len(seg["words"]) / dur, 2), wpm=round(len(seg["words"]) / dur * 60),
            speech_seconds=round(speech, 2), speech_ratio=round(speech / dur, 2),
            loudness_db=_mean_db(_window(mix_env, start, end)),
            motion=round(statistics.fmean(motion_vals), 2) if motion_vals else 0.0,
            caption_clear=_caption_band_clear(keys[1]),
            arousal=arousal, valence=valence,
            topic_overlap=round(len(stems & topic_words) / max(1, len(topic_words)), 2),
            link_to_previous=_overlap(stems, prev_tokens) if i else 1.0,
            keyframes=[str(k.relative_to(out)).replace("\\", "/") for k in keys],
            **{k: comp[k] for k in ("brightness", "contrast", "saturation", "warmth", "sharpness", "focus_x", "focus_y")},
        )
        prev_tokens = stems
        if i == 0:
            if not HOOK_MIN_SECONDS <= dur <= HOOK_MAX_SECONDS:
                report.flags.append(f"Hook lasts {dur:.1f}s; the rule is {HOOK_MIN_SECONDS:g}-{HOOK_MAX_SECONDS:g}s")
            if not HOOK_MIN_WORDS <= report.words <= HOOK_MAX_WORDS:
                report.flags.append(f"Hook has {report.words} words; the rule is {HOOK_MIN_WORDS}-{HOOK_MAX_WORDS}")
        if (i > 0 or _hook_pace_applies(report.words)) and report.words and not MIN_WPM <= report.wpm <= MAX_WPM:
            pace = "fast" if report.wpm > MAX_WPM else "slow"
            report.flags.append(f"Narration too {pace}: {report.wpm:g} wpm (rule {MIN_WPM}-{MAX_WPM})")
        if dur > 8 and report.motion < 1.5:
            report.flags.append(f"{dur:.1f}s with almost no on-screen change (motion {report.motion})")
        if report.speech_ratio < 0.55:
            report.flags.append(f"Only {report.speech_ratio:.0%} of the scene is voiced (dead air)")
        if not report.caption_clear:
            report.flags.append("Caption band has low contrast at mid-scene; subtitles may be hard to read")
        if comp["brightness"] < 0.08:
            report.flags.append("Very dark frame at mid-scene")
        if not (0.3 <= comp["focus_x"] <= 0.7):
            report.flags.append(f"Visual weight sits far off-centre (x={comp['focus_x']}) for a vertical frame")
        if i and report.link_to_previous == 0 and report.topic_overlap == 0:
            report.flags.append("Shares no key words with the previous scene or the topic (possible coherence jump)")
        scenes.append(report)

    # ---- repeated visuals: compare mid keyframes with the caption/headline zone cropped out
    def thumb(rel: str) -> Image.Image:
        img = Image.open(out / rel).convert("RGB")
        return img.crop((0, 0, img.width, int(img.height * 0.45))).resize((24, 20))

    thumbs = [thumb(s.keyframes[1]) for s in scenes]
    for i in range(len(scenes)):
        for j in range(i + 1, len(scenes)):
            a, b = thumbs[i].tobytes(), thumbs[j].tobytes()
            if sum(abs(x - y) for x, y in zip(a, b)) / len(a) < 10:
                scenes[j].flags.append(f"Background looks the same as scene {i + 1} (repeated image)")

    # ---- transitions
    transitions: list[TransitionReport] = []
    for i in range(1, len(timeline)):
        t = timeline[i]["start"]
        lo, hi = int((t - 0.6) * SAMPLE_FPS), int((t + 0.6) * SAMPLE_FPS)
        window = [(k / SAMPLE_FPS, diffs[k]) for k in range(max(1, lo), min(len(diffs), hi))]
        peak_t, peak = max(window, key=lambda x: x[1]) if window else (None, 0.0)
        base = statistics.median(diffs) if diffs else 0
        busy = [x for x in window if x[1] > base + (peak - base) * 0.25]
        prev_words, next_words = timeline[i - 1]["words"], timeline[i]["words"]
        last_voice = (prev_words[-1][1] + 0.35) if prev_words else timeline[i - 1]["start"]
        # true end of speech: last voiced envelope frame before the cut
        idx = int(t / HOP)
        j = idx
        while j > 0 and not voice_mask[min(j, len(voice_mask) - 1)]:
            j -= 1
        voice_end = j * HOP if j > 0 else last_voice
        next_start = next_words[0][1] if next_words else t
        tr = TransitionReport(
            index=i, time=round(t, 3), detected_cut=round(peak_t, 2) if peak_t is not None else None,
            cut_offset_ms=round((peak_t - t) * 1000) if peak_t is not None else None,
            wipe_seconds=round(len(busy) / SAMPLE_FPS, 2), peak_change=round(peak, 1),
            voice_gap_ms=round((next_start - voice_end) * 1000),
            voice_bleeds=any(voice_mask[int(x / HOP)] for x in (t - 0.04, t, t + 0.04) if int(x / HOP) < len(voice_mask)),
            loudness_jump_db=round(_mean_db(_window(mix_env, t, t + 1)) - _mean_db(_window(mix_env, t - 1, t)), 1),
        )
        for k, dt in enumerate((-0.30, -0.15, -0.05, 0.05, 0.15, 0.30)):
            p = _frame_at(video, t + dt, out / "frames" / f"t{i}_{k}.jpg", width=135)
            tr.strip.append(str(p.relative_to(out)).replace("\\", "/"))
        if tr.voice_bleeds:
            tr.flags.append("Narration is still sounding at the cut")
        if tr.voice_gap_ms > (1300 if i == 1 else 1100):
            tr.flags.append(f"{tr.voice_gap_ms} ms of silence across the cut; pacing sags here")
        elif tr.voice_gap_ms < 250:
            tr.flags.append(f"Only {tr.voice_gap_ms} ms between sentences; the cut feels rushed")
        if tr.cut_offset_ms is not None and abs(tr.cut_offset_ms) > 250:
            tr.flags.append(f"Biggest visual change is {tr.cut_offset_ms:+} ms from the scheduled cut")
        if abs(tr.loudness_jump_db) > 6:
            tr.flags.append(f"Loudness jumps {tr.loudness_jump_db:+} dB across the cut")
        transitions.append(tr)

    # ---- subtitle sync
    all_words = [(w[0], w[1], seg["end"]) for seg in timeline for w in seg["words"]]
    voiced = sum(any(_window([float(v) for v in voice_mask], ws, ws + 0.15)) for _, ws, _ in all_words)
    onsets = _onsets(voice_mask)
    starts = [ws for _, ws, _ in all_words]
    offsets = []
    for o in onsets:
        nearest = min(starts, key=lambda s: abs(s - o)) if starts else None
        if nearest is not None and abs(nearest - o) < 0.5:
            offsets.append(round((nearest - o) * 1000))
    hidden = [f"{w} @{ws:.2f}s" for w, ws, end in all_words if ws > end - WIPE_OUT]
    short = []
    for seg in timeline:
        chunks = group_captions(seg["words"], lambda w: w[0], lambda w: w[1], end=seg["end"] - WIPE_OUT)
        for a, b in zip(chunks, chunks[1:] + [None]):
            shown = (b[0][1] if b else seg["end"] - WIPE_OUT) - a[0][1]
            if shown < 0.35:
                short.append(f"\"{' '.join(w[0] for w in a)}\" on screen {shown * 1000:.0f} ms")
    sync = SyncReport(
        words=len(all_words), voiced_at_start_ratio=round(voiced / max(1, len(all_words)), 3),
        onset_offsets_ms=offsets,
        median_offset_ms=statistics.median(offsets) if offsets else None,
        worst_offset_ms=max(offsets, key=abs) if offsets else None,
        hidden_words=hidden, short_chunks=short,
    )
    if sync.voiced_at_start_ratio < 0.9:
        sync.flags.append(f"{1 - sync.voiced_at_start_ratio:.0%} of highlighted words start in silence")
    if sync.median_offset_ms is not None and abs(sync.median_offset_ms) > 120:
        sync.flags.append(f"Subtitles are systematically {sync.median_offset_ms:+} ms off the voice "
                          "(positive = highlight late)")
    if sync.worst_offset_ms is not None and abs(sync.worst_offset_ms) > 250:
        sync.flags.append(f"Worst word is {sync.worst_offset_ms:+} ms off")
    if hidden:
        sync.flags.append(f"{len(hidden)} word(s) start after captions hide for the wipe")
    if short:
        sync.flags.append(f"{len(short)} caption chunk(s) shown under 350 ms (too short to read)")

    # ---- narrative + emotion summaries
    kinds = [s.kind for s in scenes]
    arc = [s.stage for s in scenes]
    story = []
    if kinds and kinds[-1] != "cta":
        story.append("No closing call-to-action scene")
    if scenes and not re.search(r"[?]|\b(never|wrong|stop|secret|why|what|how|but)\b", scenes[0].narration.lower()):
        story.append("Hook has no question, contradiction or open loop (curiosity)")
    links = [s.link_to_previous for s in scenes[1:]]
    coherence = round(statistics.fmean([min(1.0, s.topic_overlap + s.link_to_previous) for s in scenes[1:]]), 2) if links else 1.0
    if coherence < 0.12:
        story.append(f"Low lexical continuity between scenes ({coherence})")

    def norm(vals: list[float]) -> list[float]:
        lo, hi = min(vals), max(vals)
        return [round((v - lo) / (hi - lo), 3) if hi > lo else 0.5 for v in vals]

    audio_i = norm([s.loudness_db + 10 * s.speech_ratio for s in scenes])
    visual_i = norm([s.motion + 20 * s.saturation + 10 * s.contrast for s in scenes])
    language_i = [s.arousal for s in scenes]
    combined = [round((a + v + l) / 3, 3) for a, v, l in zip(audio_i, visual_i, language_i)]
    # The arc check uses what production controls (voice + picture); word intensity is reported beside it.
    production = [round((a + v) / 2, 3) for a, v in zip(audio_i, visual_i)]
    emotion = []
    missing = [st for st in STAGES if st not in arc]
    order = [STAGES.index(st) for st in arc if st in STAGES]
    if missing:
        emotion.append(f"Arc is missing: {', '.join(missing)}")
    if order != sorted(order):
        emotion.append("Arc stages are out of order (expected curiosity → context → discovery → escalation → payoff)")
    by_stage = {st: statistics.fmean([p for p, a in zip(production, arc) if a == st]) for st in STAGES if st in arc}
    if {"context", "discovery", "escalation"} <= by_stage.keys():
        if not by_stage["context"] < by_stage["escalation"]:
            emotion.append("No build-up: escalation is not more intense than context")
        if by_stage["discovery"] > by_stage["escalation"] + 0.05:
            emotion.append("Escalation is calmer than the discovery; the peak comes too early")
    if "payoff" in by_stage and "escalation" in by_stage and by_stage["payoff"] > by_stage["escalation"] + 0.05:
        emotion.append("Payoff is more intense than the escalation; the ending does not resolve")
    if len(combined) >= 3 and max(combined) - min(combined) < 0.15:
        emotion.append("Flat intensity: every scene lands at the same energy")
    valences = [s.valence for s in scenes]
    if len(valences) >= 2 and valences[-1] < valences[0]:
        emotion.append("Ends on a more negative note than it starts (no resolution)")

    repeated = [f for s in scenes for f in s.flags if "repeated image" in f]
    non_hook = [s for s in scenes if s.words and (s.index > 0 or _hook_pace_applies(s.words))]
    total_wpm = round(sum(s.words for s in scenes) / max(duration, 0.1) * 60)
    rules = [
        ("Hook 3-5 s", bool(scenes) and HOOK_MIN_SECONDS <= scenes[0].duration <= HOOK_MAX_SECONDS,
         f"{scenes[0].duration}s" if scenes else "-"),
        ("Hook 5-12 words", bool(scenes) and HOOK_MIN_WORDS <= scenes[0].words <= HOOK_MAX_WORDS,
         f"{scenes[0].words} words" if scenes else "-"),
        ("Narration 140-160 wpm", MIN_WPM <= total_wpm <= MAX_WPM and all(MIN_WPM <= s.wpm <= MAX_WPM for s in non_hook),
         f"{total_wpm} wpm overall · scenes {min((s.wpm for s in non_hook), default=0):g}-{max((s.wpm for s in non_hook), default=0):g}"),
        ("No repeated background", not repeated, f"{len(repeated)} repeat(s)"),
        ("Arc: curiosity → context → discovery → escalation → payoff", not missing and order == sorted(order),
         " → ".join(dict.fromkeys(arc))),
        ("Arc builds to escalation, then resolves", not any(k in f for f in emotion for k in ("build-up", "too early", "does not resolve")),
         " · ".join(f"{k} {v:.2f}" for k, v in by_stage.items())),
    ]

    total_words = sum(s.words for s in scenes)
    result = {
        "reel": str(video), "title": spec.get("title", ""), "duration": round(duration, 2),
        "timeline_duration": round(timeline[-1]["end"], 2) if timeline else 0,
        "scene_count": len(scenes), "words": total_words,
        "words_per_minute": total_wpm,
        "average_shot_seconds": round(statistics.fmean([s.duration for s in scenes]), 2) if scenes else 0,
        "integrated_loudness_db": _mean_db(mix_env), "voice_threshold_db": round(voice_threshold, 1),
        "scenes": [asdict(s) for s in scenes], "transitions": [asdict(t) for t in transitions],
        "sync": asdict(sync),
        "rules": [{"rule": r, "passed": ok, "measured": m} for r, ok, m in rules],
        "narrative": {"arc": arc, "kinds": kinds, "coherence": coherence, "flags": story},
        "emotion": {"audio": audio_i, "visual": visual_i, "language": language_i, "combined": combined, "production": production, "by_stage": {k: round(v, 3) for k, v in by_stage.items()},
                    "valence": valences, "flags": emotion},
        "curves": {"diff": [round(d, 1) for d in diffs], "voice_db": [round(v, 1) for v in voice_env[::2]],
                   "words": [[w, round(ws, 3)] for w, ws, _ in all_words]},
    }
    (out / "inspection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "report.html").write_text(_html(result), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------- report

def _flags(items: list[str]) -> str:
    if not items:
        return '<p class="ok">✓ No issues found</p>'
    return "<ul class='flags'>" + "".join(f"<li>⚠ {html.escape(f)}</li>" for f in items) + "</ul>"


def _timeline_svg(r: dict) -> str:
    W, H, pad = 1000, 230, 40
    dur = max(r["duration"], r["timeline_duration"], 0.1)
    x = lambda t: pad + (W - 2 * pad) * t / dur  # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Timeline of scenes, voice level, visual change and subtitle words">']
    for s in r["scenes"]:
        parts.append(f'<rect class="band{s["index"] % 2}" x="{x(s["start"]):.1f}" y="20" width="{x(s["end"]) - x(s["start"]):.1f}" height="{H - 50}">'
                     f'<title>Scene {s["index"] + 1} · {html.escape(s["kind"])} · {s["start"]:.2f}–{s["end"]:.2f}s</title></rect>')
        parts.append(f'<text class="lab" x="{x(s["start"]) + 4:.1f}" y="34">{s["index"] + 1} {html.escape(s["kind"])}</text>')
    voice = r["curves"]["voice_db"]
    pts = " ".join(f"{x(i * HOP * 2):.1f},{120 - max(0, v + 60) * 1.4:.1f}" for i, v in enumerate(voice))
    parts.append(f'<polyline class="s1" points="{pts}"/>')
    diff = r["curves"]["diff"]
    top = max(diff) or 1
    pts = " ".join(f"{x(i / SAMPLE_FPS):.1f},{H - 32 - 60 * d / top:.1f}" for i, d in enumerate(diff))
    parts.append(f'<polyline class="s2" points="{pts}"/>')
    for text, t in r["curves"]["words"]:
        parts.append(f'<line class="tick" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="128" y2="140"><title>“{html.escape(text)}” highlighted at {t:.2f}s</title></line>')
    parts.append(f'<text class="lab" x="{pad}" y="{H - 6}">0s</text><text class="lab" x="{W - pad - 30}" y="{H - 6}">{dur:.1f}s</text>')
    parts.append("</svg>")
    return "".join(parts)


def _emotion_svg(r: dict) -> str:
    e, n = r["emotion"], r["scene_count"]
    if n < 2:
        return ""
    W, H, pad = 1000, 260, 50
    x = lambda i: pad + (W - 2 * pad) * i / (n - 1)  # noqa: E731
    y = lambda v: H - 30 - (H - 60) * v  # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Emotional intensity per scene, indexed 0 to 1">']
    for g in (0, 0.5, 1):
        parts.append(f'<line class="grid" x1="{pad}" x2="{W - pad}" y1="{y(g)}" y2="{y(g)}"/><text class="lab" x="8" y="{y(g) + 4}">{g}</text>')
    series = [("audio", "Voice energy", "s1"), ("visual", "Visual energy", "s2"), ("language", "Word intensity", "s3"),
              ("production", "Voice + picture (arc check)", "s4")]
    for key, name, cls in series:
        vals = e[key]
        parts.append(f'<polyline class="{cls}" points="{" ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))}"/>')
        for i, v in enumerate(vals):
            parts.append(f'<circle class="{cls}d" cx="{x(i):.1f}" cy="{y(v):.1f}" r="5"><title>{name} · scene {i + 1}: {v}</title></circle>')
        parts.append(f'<text class="lab" x="{x(n - 1) + 8:.1f}" y="{y(vals[-1]) + 4:.1f}">{name}</text>')
    for i in range(n):
        parts.append(f'<text class="lab" text-anchor="middle" x="{x(i):.1f}" y="{H - 8}">S{i + 1} {html.escape(r["scenes"][i]["stage"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _html(r: dict) -> str:
    esc = html.escape
    scene_rows = "".join(
        f"<tr><td>{s['index'] + 1}</td><td>{esc(s['stage'])}</td><td>{s['start']:.2f}–{s['end']:.2f}</td><td>{s['duration']}</td>"
        f"<td>{s['words']}</td><td>{s['wpm']:g}</td><td>{s['speech_ratio']:.0%}</td><td>{s['loudness_db']}</td>"
        f"<td>{s['motion']}</td><td>{s['brightness']}</td><td>{s['saturation']}</td><td>{s['warmth']}</td>"
        f"<td>{s['focus_x']}, {s['focus_y']}</td><td>{'yes' if s['caption_clear'] else 'no'}</td>"
        f"<td>{s['arousal']}</td><td>{s['valence']}</td><td>{s['topic_overlap']}</td><td>{s['link_to_previous']}</td></tr>"
        for s in r["scenes"])
    scene_cards = "".join(
        f"<section class='card'><h3>Scene {s['index'] + 1} · {esc(s['stage'])} <span class='muted'>{s['start']:.2f}–{s['end']:.2f}s</span></h3>"
        f"<p class='head'>{esc(s['headline'])}</p><p>“{esc(s['narration'])}”</p>"
        f"<div class='frames'>{''.join(f'<figure><img src=\"{k}\"><figcaption>{lab}</figcaption></figure>' for k, lab in zip(s['keyframes'], ('after wipe-in', 'middle', 'before wipe-out')))}</div>"
        f"{_flags(s['flags'])}</section>" for s in r["scenes"])
    trans = "".join(
        f"<section class='card'><h3>Cut {t['index']} → scene {t['index'] + 1} <span class='muted'>@ {t['time']:.2f}s</span></h3>"
        f"<div class='strip'>{''.join(f'<img src=\"{p}\">' for p in t['strip'])}</div>"
        f"<p class='muted'>−300 ms … +300 ms · wipe ≈ {t['wipe_seconds']}s · peak change {t['peak_change']} · "
        f"cut offset {t['cut_offset_ms']} ms · voice gap {t['voice_gap_ms']} ms · loudness {t['loudness_jump_db']:+} dB</p>"
        f"{_flags(t['flags'])}</section>" for t in r["transitions"])
    sync = r["sync"]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reel inspection · {esc(r['title'])}</title><style>
.viz-root{{color-scheme:light;--surface-1:#fff;--surface-2:#f5f5f4;--text-primary:#191919;--text-secondary:#666;--grid:#e5e5e5;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#6a4ce2;--warn:#b45309}}
@media (prefers-color-scheme:dark){{.viz-root{{color-scheme:dark;--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#333;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#9887ef;--warn:#f0b35a}}}}
body{{margin:0;font:15px/1.5 system-ui,sans-serif}} .viz-root{{background:var(--surface-1);color:var(--text-primary);min-height:100vh;padding:24px 32px;max-width:1200px;margin:auto}}
h1{{margin:0 0 4px}} h2{{margin-top:36px;border-bottom:1px solid var(--grid);padding-bottom:4px}} .muted,.lab{{color:var(--text-secondary);fill:var(--text-secondary);font-size:13px}}
.tiles{{display:flex;gap:12px;flex-wrap:wrap}} .tile{{background:var(--surface-2);border-radius:8px;padding:10px 16px}} .tile b{{display:block;font-size:22px}}
.card{{background:var(--surface-2);border-radius:8px;padding:12px 16px;margin:12px 0}} .head{{font-weight:700;letter-spacing:.04em}}
.frames{{display:flex;gap:10px}} figure{{margin:0}} figure img{{width:180px;border-radius:6px}} figcaption{{font-size:12px;color:var(--text-secondary);text-align:center}}
.strip{{display:flex;gap:4px}} .strip img{{width:100px;border-radius:4px}}
.flags{{color:var(--warn);padding-left:18px}} .bad{{color:var(--warn);font-weight:600}} .rules td{{text-align:left}} .rules{{display:table;width:auto}} .ok{{color:var(--series-3)}}
table{{border-collapse:collapse;font-size:13px;width:100%;overflow-x:auto;display:block}} th,td{{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}} th:nth-child(2),td:nth-child(2){{text-align:left}}
svg{{width:100%;height:auto}} polyline{{fill:none;stroke-width:2}} .s1{{stroke:var(--series-1)}} .s2{{stroke:var(--series-2)}} .s3{{stroke:var(--series-3)}} .s4{{stroke:var(--series-4);stroke-dasharray:6 4}}
.s1d{{fill:var(--series-1)}} .s2d{{fill:var(--series-2)}} .s3d{{fill:var(--series-3)}} .s4d{{fill:var(--series-4)}} circle{{stroke:var(--surface-1);stroke-width:2}}
.band0{{fill:var(--surface-2)}} .band1{{fill:var(--grid)}} .grid{{stroke:var(--grid)}} .tick{{stroke:var(--text-primary);stroke-width:1.5}} .legend span{{margin-right:16px}} .sw{{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:6px}}
</style></head><body><div class="viz-root">
<h1>{esc(r['title'])}</h1><p class="muted">Offline inspection: no LLM or network calls. {esc(r['reel'])}</p>
<div class="tiles"><div class="tile">Duration<b>{r['duration']}s</b></div><div class="tile">Scenes<b>{r['scene_count']}</b></div>
<div class="tile">Avg shot<b>{r['average_shot_seconds']}s</b></div><div class="tile">Pace<b>{r['words_per_minute']} wpm</b></div>
<div class="tile">Loudness<b>{r['integrated_loudness_db']} dBFS</b></div><div class="tile">Subtitle offset<b>{sync['median_offset_ms']} ms</b></div>
<div class="tile">Coherence<b>{r['narrative']['coherence']}</b></div></div>

<h2>Your rules</h2><table class="rules"><thead><tr><th>Rule</th><th>Result</th><th>Measured</th></tr></thead><tbody>{''.join(f"<tr><td>{esc(x['rule'])}</td><td class='{'ok' if x['passed'] else 'bad'}'>{'✓ pass' if x['passed'] else '✗ fail'}</td><td>{esc(x['measured'])}</td></tr>" for x in r['rules'])}</tbody></table>

<h2>1 · Scene changes &amp; timeline</h2>
<p class="legend"><span><i class="sw" style="background:var(--series-1)"></i>Narration level</span><span><i class="sw" style="background:var(--series-2)"></i>Frame-to-frame visual change</span><span>│ Subtitle word highlight</span> Shaded bands are the scheduled scenes; hover a band for its times.</p>
{_timeline_svg(r)}

<h2>2 · Visual composition (per scene)</h2>{scene_cards}

<h2>3 · Transitions</h2>{trans}

<h2>4 · Subtitle synchronization</h2>
<p>{sync['words']} words · {sync['voiced_at_start_ratio']:.0%} start on voiced audio · median highlight offset {sync['median_offset_ms']} ms · worst {sync['worst_offset_ms']} ms
<span class="muted">(measured against {len(sync['onset_offsets_ms'])} speech onsets after pauses; positive = highlight appears after the voice)</span></p>
{_flags(sync['flags'])}
{''.join(f'<p class="muted">{esc(x)}</p>' for x in (sync['hidden_words'] + sync['short_chunks'])[:20])}

<h2>5 · Narrative coherence</h2>
<p>Arc: {' → '.join(esc(k) for k in r['narrative']['arc'])} · lexical continuity {r['narrative']['coherence']}
<span class="muted">(heuristic: shared key words with the topic and the previous scene)</span></p>{_flags(r['narrative']['flags'])}

<h2>6 · Emotional progression</h2>
<p class="muted">Each measure is indexed 0–1 across the reel's own scenes. Voice energy = loudness + voiced share; visual energy = motion + saturation + contrast; word intensity = a high-arousal word list. These are heuristics, not a model's judgment.</p>
<p class="legend"><span><i class="sw" style="background:var(--series-1)"></i>Voice energy</span><span><i class="sw" style="background:var(--series-2)"></i>Visual energy</span><span><i class="sw" style="background:var(--series-3)"></i>Word intensity</span><span><i class="sw" style="background:var(--series-4)"></i>Voice + picture (used for the arc check)</span></p>
{_emotion_svg(r)}{_flags(r['emotion']['flags'])}

<h2>7 · Pacing, audio &amp; composition table</h2>
<table><thead><tr><th>#</th><th>Stage</th><th>Time (s)</th><th>Dur</th><th>Words</th><th>WPM</th><th>Voiced</th><th>dBFS</th><th>Motion</th>
<th>Bright</th><th>Sat</th><th>Warm</th><th>Focus x,y</th><th>Caption clear</th><th>Arousal</th><th>Valence</th><th>Topic</th><th>Link prev</th></tr></thead><tbody>{scene_rows}</tbody></table>
</div></body></html>"""


# ---------------------------------------------------------------------------- CLI

def find_reel_dir(path: Path) -> Path:
    for candidate in (path, path / "reel"):
        if (candidate / "reel.mp4").exists() and (candidate / "timeline.json").exists():
            return candidate
    raise SystemExit(f"No reel.mp4 + timeline.json in {path} or {path / 'reel'}")


def _latest(output: Path) -> Path:
    found = sorted(output.glob("*/reel.mp4"), key=lambda p: p.stat().st_mtime) + \
        sorted(output.glob("*/reel/reel.mp4"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"No reels under {output}")
    return max(found, key=lambda p: p.stat().st_mtime).parent


def _summary(r: dict) -> str:
    lines = [f"{r['title']}  ({r['duration']}s, {r['scene_count']} scenes, {r['words_per_minute']} wpm)"]
    lines += [f"  [{'PASS' if x['passed'] else 'FAIL'}] {x['rule']}: {x['measured']}" for x in r["rules"]]
    for s in r["scenes"]:
        lines.append(f"  S{s['index'] + 1} {s['stage']:<10} {s['duration']:>5}s  {s['words']:>3} words  {s['wpm']:>4g} wpm  "
                     f"voiced {s['speech_ratio']:.0%}  {s['loudness_db']} dB  motion {s['motion']}")
        lines += [f"      ! {f}" for f in s["flags"]]
    for t in r["transitions"]:
        lines.append(f"  cut {t['index']} @{t['time']}s  gap {t['voice_gap_ms']} ms  offset {t['cut_offset_ms']} ms")
        lines += [f"      ! {f}" for f in t["flags"]]
    sync = r["sync"]
    lines.append(f"  subtitles: median {sync['median_offset_ms']} ms, worst {sync['worst_offset_ms']} ms, "
                 f"{sync['voiced_at_start_ratio']:.0%} voiced at start")
    lines += [f"      ! {f}" for f in sync["flags"] + r["narrative"]["flags"] + r["emotion"]["flags"]]
    lines.append(f"  emotion (combined): {r['emotion']['combined']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect a rendered reel offline (no LLM, no network).")
    parser.add_argument("run", nargs="?", type=Path, help="run folder (output/<run>) or its reel/ folder")
    parser.add_argument("--latest", action="store_true", help="inspect the newest reel under output/")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args(argv)
    if not args.run and not args.latest:
        parser.error("give a run folder or --latest")
    reel_dir = _latest(args.output) if args.latest else find_reel_dir(args.run)
    result = inspect_reel(reel_dir)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(_summary(result))
    print(f"\nReport: {(reel_dir / 'inspection' / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
