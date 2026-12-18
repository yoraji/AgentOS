"""Turns a ReelSpec into narration audio plus a frame-accurate timeline (scenes, words, cues)."""

import re
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from app.services import speech
from app.services.motion.arc import (
    HOOK_MAX_SECONDS, HOOK_MIN_SECONDS, MAX_WPM, MIN_WPM, STAGE_ACCENT, TARGET_WPM, default_stages,
)
from app.services.motion.spec import ReelScene, ReelSpec

SAMPLE_RATE = speech.SAMPLE_RATE
LEAD_SECONDS = 0.18
TAIL_SECONDS = 0.38
FINAL_TAIL_SECONDS = 1.1
SILENCE_THRESHOLD = 250
MAX_PAUSE_SECONDS = 0.30
LOOSER_PAUSES = (MAX_PAUSE_SECONDS, 0.45, 0.6, 0.75)


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class TimedScene:
    spec: ReelScene
    start: float
    end: float
    accent: str
    words: list[Word] = field(default_factory=list)
    cues: list[float] = field(default_factory=list)  # absolute seconds
    stage: str = "context"
    voice_rate: int = 1


@dataclass(frozen=True)
class Timeline:
    scenes: list[TimedScene]
    narration_path: Path
    voice_provider: str

    @property
    def duration(self) -> float:
        return self.scenes[-1].end


def time_words(text: str, marks: list[tuple[int, float]], duration: float) -> list[Word]:
    """Map voice marks onto whitespace tokens; tokens without a mark are interpolated by length."""
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    starts: list[float | None] = [
        next((sec for pos, sec in marks if begin <= pos < end), None) for _, begin, end in tokens
    ]
    if starts[0] is None:
        starts[0] = 0.0
    anchors = [i for i, s in enumerate(starts) if s is not None] + [len(tokens)]
    times = [s if s is not None else 0.0 for s in starts] + [duration]
    offsets = [begin for _, begin, _ in tokens] + [len(text)]
    for a, b in zip(anchors, anchors[1:]):
        for i in range(a + 1, b):
            ratio = (offsets[i] - offsets[a]) / max(1, offsets[b] - offsets[a])
            times[i] = times[a] + (times[b] - times[a]) * ratio
    return [Word(tok, times[i], max(times[i], times[i + 1])) for i, (tok, _, _) in enumerate(tokens)]


def _normalize(word: str) -> str:
    return re.sub(r"[^\w]", "", word).lower()


def resolve_cues(cues: list[str], words: list[Word]) -> list[float]:
    """Each cue matches the next occurrence of its word after the previous cue."""
    out: list[float] = []
    index = 0
    for cue in cues:
        for i in range(index, len(words)):
            if _normalize(words[i].text) == _normalize(cue):
                out.append(words[i].start)
                index = i + 1
                break
        else:
            raise ValueError(f"Cue word {cue!r} is not in the narration (in order): {' '.join(w.text for w in words)!r}")
    return out


def _read_trimmed(path: Path) -> array:
    with wave.open(str(path), "rb") as reader:
        data = array("h")
        data.frombytes(reader.readframes(reader.getnframes()))
    end = len(data)
    while end > 0 and abs(data[end - 1]) < SILENCE_THRESHOLD:
        end -= 1
    return data[: min(len(data), end + int(0.05 * SAMPLE_RATE))]


def tighten_pauses(
    clip: array, marks: list[tuple[int, float]], max_pause: float = MAX_PAUSE_SECONDS,
) -> tuple[array, list[tuple[int, float]]]:
    """Shorten long pauses between sentences to keep the pace up, moving word marks to match."""
    block = int(0.02 * SAMPLE_RATE)
    keep = int(max_pause * SAMPLE_RATE)
    cuts: list[tuple[int, int]] = []  # removed sample ranges
    run_start: int | None = None
    for b0 in range(0, len(clip) + block, block):
        seg = clip[b0 : b0 + block]
        if len(seg) and max(abs(s) for s in seg) < SILENCE_THRESHOLD:
            run_start = b0 if run_start is None else run_start
            continue
        if run_start is not None and b0 - run_start > keep and len(seg):
            cuts.append((run_start + keep // 2, b0 - (keep - keep // 2)))
        run_start = None

    out = array("h")
    position = 0
    for begin, end in cuts:
        out.extend(clip[position:begin])
        position = end
    out.extend(clip[position:])

    def shift(seconds: float) -> float:
        at = seconds * SAMPLE_RATE
        return (at - sum(max(0.0, min(at, end) - begin) for begin, end in cuts)) / SAMPLE_RATE

    return out, [(pos, shift(sec)) for pos, sec in marks]


def _tail_bounds(index: int, count: int) -> tuple[float, float]:
    if index == count - 1:
        return 0.9, 1.6  # room to land the ending
    if index == 0:
        return 0.3, 0.7  # a short beat after the hook; slower speech beats dead air
    return 0.22, 0.75


def _duration_window(index: int, words: int) -> tuple[float, float]:
    """Allowed scene length: the hook is held to 3-5 s, every other scene to 140-160 words per minute."""
    low, high = words * 60 / MAX_WPM, words * 60 / MIN_WPM
    if index == 0:  # 3-5 s, and also 140-160 wpm whenever both fit (hooks of about 7-13 words)
        both = max(low, HOOK_MIN_SECONDS), min(high, HOOK_MAX_SECONDS)
        return both if both[0] <= both[1] else (HOOK_MIN_SECONDS, HOOK_MAX_SECONDS)
    return low, high


def plan_scene(index: int, count: int, words: int, clip_seconds: float) -> tuple[float, int, float]:
    """Pick the silence after a scene's voice so the scene meets its pace window.

    Returns ``(tail_seconds, rate_change, miss_seconds)``: ``rate_change`` is +1 when the voice must speed up,
    -1 when it must slow down, 0 when a tail fits; ``miss_seconds`` is how far outside the window it lands.
    """
    lo_tail, hi_tail = _tail_bounds(index, count)
    low, high = _duration_window(index, words)
    base = LEAD_SECONDS + clip_seconds
    if base + hi_tail < low:
        return hi_tail, -1, low - (base + hi_tail)
    if base + lo_tail > high:
        return lo_tail, +1, base + lo_tail - high
    ideal = min(high, max(low, words * 60 / TARGET_WPM))
    duration = min(base + hi_tail, max(base + lo_tail, ideal))
    return duration - base, 0, 0.0


def _voice_clips(spec: ReelSpec, work_dir: Path) -> tuple[list[array], list[list[tuple[int, float]]], list[int]]:
    """Synthesize every scene, re-speaking scenes at a faster or slower voice rate until each fits its pace."""
    texts = [scene.narration for scene in spec.scenes]
    count = len(texts)
    rates = [spec.voice_rate] * count
    best: list[tuple[float, array, list[tuple[int, float]], int] | None] = [None] * count
    pending = list(range(count))
    tried: list[set[int]] = [set() for _ in range(count)]
    for _ in range(5):
        for rate in sorted({rates[i] for i in pending}):
            group = [i for i in pending if rates[i] == rate]
            paths = [work_dir / f"voice_{i}_r{rate}.wav" for i in group]
            marks = speech.synthesize([texts[i] for i in group], paths, voice=spec.voice, rate=rate)
            for i, path, scene_marks in zip(group, paths, marks, strict=True):
                raw = _read_trimmed(path)
                tried[i].add(rate)
                # Too fast? First let the pauses between sentences breathe, as a narrator would,
                # and only then slow the voice itself.
                for max_pause in LOOSER_PAUSES:
                    clip, moved = tighten_pauses(raw, scene_marks, max_pause)
                    _, change, miss = plan_scene(i, count, len(texts[i].split()), len(clip) / SAMPLE_RATE)
                    if change != -1:
                        break
                if best[i] is None or miss < best[i][0]:
                    best[i] = (miss, clip, moved, rate)
                # Stay within 2 steps of the base voice so the speaking speed never jumps audibly.
                if change and (rate + change) not in tried[i] and abs(rate + change - spec.voice_rate) <= 2:
                    rates[i] = rate + change
        pending = [i for i in range(count) if rates[i] not in tried[i]]
        if not pending:
            break
    chosen = [b for b in best if b is not None]
    return [c[1] for c in chosen], [c[2] for c in chosen], [c[3] for c in chosen]


def build_timeline(spec: ReelSpec, work_dir: Path) -> Timeline:
    work_dir.mkdir(parents=True, exist_ok=True)
    texts = [scene.narration for scene in spec.scenes]
    count = len(texts)
    if speech.available():
        clips, marks, rates = _voice_clips(spec, work_dir)
        provider = "windows_sapi"
    else:  # No local voice: keep the reel readable (captions + music) at the target pace.
        marks = [[] for _ in texts]
        rates = [spec.voice_rate] * count
        clips = [
            array("h", bytes(2 * int(SAMPLE_RATE * max(1.5, len(t.split()) * 60 / TARGET_WPM - LEAD_SECONDS - 0.4))))
            for t in texts
        ]
        provider = "silent"

    stages = [scene.stage for scene in spec.scenes]
    fallback_stages = default_stages(count)
    narration = array("h")
    scenes: list[TimedScene] = []
    for i, (scene, clip, scene_marks) in enumerate(zip(spec.scenes, clips, marks, strict=True)):
        start = len(narration) / SAMPLE_RATE
        voice_start = start + LEAD_SECONDS
        tail, _, _ = plan_scene(i, count, len(scene.narration.split()), len(clip) / SAMPLE_RATE)
        narration.extend(array("h", bytes(2 * int(LEAD_SECONDS * SAMPLE_RATE))))
        narration.extend(clip)
        narration.extend(array("h", bytes(2 * int(tail * SAMPLE_RATE))))
        words = [
            Word(w.text, w.start + voice_start, w.end + voice_start)
            for w in time_words(scene.narration, scene_marks, len(clip) / SAMPLE_RATE)
        ]
        stage = stages[i] or fallback_stages[i]
        cues = resolve_cues(scene.cues, words)
        if stage == "discovery" and not cues and words:
            cues = [words[0].start]  # the reveal lands with a punch on its first word
        accent = scene.accent or (STAGE_ACCENT[stage] if stages[i] else spec.palette[i % len(spec.palette)])
        scenes.append(TimedScene(
            spec=scene,
            start=start,
            end=len(narration) / SAMPLE_RATE,
            accent=accent,
            words=words,
            cues=cues,
            stage=stage,
            voice_rate=rates[i],
        ))

    narration_path = work_dir / "narration.wav"
    with wave.open(str(narration_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(narration.tobytes())
    return Timeline(scenes=scenes, narration_path=narration_path, voice_provider=provider)
