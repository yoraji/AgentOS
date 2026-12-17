"""Turns a ReelSpec into narration audio plus a frame-accurate timeline (scenes, words, cues)."""

import re
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from app.services import speech
from app.services.motion.spec import ReelScene, ReelSpec

SAMPLE_RATE = speech.SAMPLE_RATE
LEAD_SECONDS = 0.18
TAIL_SECONDS = 0.38
FINAL_TAIL_SECONDS = 1.1
SILENCE_THRESHOLD = 250
MAX_PAUSE_SECONDS = 0.30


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


def tighten_pauses(clip: array, marks: list[tuple[int, float]]) -> tuple[array, list[tuple[int, float]]]:
    """Shorten long pauses between sentences to keep the pace up, moving word marks to match."""
    block = int(0.02 * SAMPLE_RATE)
    keep = int(MAX_PAUSE_SECONDS * SAMPLE_RATE)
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


def build_timeline(spec: ReelSpec, work_dir: Path) -> Timeline:
    work_dir.mkdir(parents=True, exist_ok=True)
    texts = [scene.narration for scene in spec.scenes]
    if speech.available():
        paths = [work_dir / f"voice_{i}.wav" for i in range(len(texts))]
        marks = speech.synthesize(texts, paths, voice=spec.voice, rate=spec.voice_rate)
        tightened = [tighten_pauses(_read_trimmed(p), m) for p, m in zip(paths, marks, strict=True)]
        clips = [clip for clip, _ in tightened]
        marks = [m for _, m in tightened]
        provider = "windows_sapi"
    else:  # No local voice: keep the reel readable (captions + music) at a natural reading pace.
        marks = [[] for _ in texts]
        clips = [array("h", bytes(2 * int(SAMPLE_RATE * max(1.5, len(t) / 15.0)))) for t in texts]
        provider = "silent"

    narration = array("h")
    scenes: list[TimedScene] = []
    for i, (scene, clip, scene_marks) in enumerate(zip(spec.scenes, clips, marks, strict=True)):
        start = len(narration) / SAMPLE_RATE
        voice_start = start + LEAD_SECONDS
        tail = FINAL_TAIL_SECONDS if i == len(spec.scenes) - 1 else TAIL_SECONDS
        narration.extend(array("h", bytes(2 * int(LEAD_SECONDS * SAMPLE_RATE))))
        narration.extend(clip)
        narration.extend(array("h", bytes(2 * int(tail * SAMPLE_RATE))))
        words = [
            Word(w.text, w.start + voice_start, w.end + voice_start)
            for w in time_words(scene.narration, scene_marks, len(clip) / SAMPLE_RATE)
        ]
        scenes.append(TimedScene(
            spec=scene,
            start=start,
            end=len(narration) / SAMPLE_RATE,
            accent=scene.accent or spec.palette[i % len(spec.palette)],
            words=words,
            cues=resolve_cues(scene.cues, words),
        ))

    narration_path = work_dir / "narration.wav"
    with wave.open(str(narration_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(narration.tobytes())
    return Timeline(scenes=scenes, narration_path=narration_path, voice_provider=provider)
