"""Converts an approved pipeline script into a ReelSpec shaped as an emotional arc.

curiosity (hook, 5-12 words) -> context -> discovery -> escalation -> payoff (CTA).
The approved wording is never changed: sentences are only regrouped into scenes. Each illustration is
used at most once; a scene without its own image gets the animated background in its stage colour.
"""

import re
import textwrap
from pathlib import Path

from PIL import Image

from app.schemas import LessonPackage
from app.services.motion.arc import HOOK_MAX_WORDS, HOOK_MIN_WORDS, STAGE_ACCENT, STAGES, Stage
from app.services.motion.spec import ReelScene, ReelSpec

VOICE = "Microsoft Zira Desktop"  # Falls back to the system default voice when not installed.
MAX_NARRATION = 400
MAX_HOOK_HEADLINE = 60
MIDDLE_STAGES: tuple[Stage, ...] = ("context", "discovery", "escalation")
STAGE_HEADLINE = {"context": "THE CONTEXT", "discovery": "THE DISCOVERY", "escalation": "WHY IT MATTERS", "payoff": "KEY TAKEAWAY"}
DUPLICATE_DIFF = 8.0  # mean per-channel difference (0-255) below which two images count as the same picture


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s]


def _split_narration(text: str) -> list[str]:
    """Whole sentences packed into scene-sized pieces; the approved wording is never changed."""
    pieces: list[str] = []
    for sentence in _sentences(text):
        for part in textwrap.wrap(sentence, MAX_NARRATION):
            if pieces and len(pieces[-1]) + 1 + len(part) <= MAX_NARRATION:
                pieces[-1] += f" {part}"
            else:
                pieces.append(part)
    return pieces


def _words(text: str) -> int:
    return len(text.split())


def _partition(sentences: list[tuple[str, int]], groups: int) -> list[list[tuple[str, int]]]:
    """Contiguous split into `groups` parts with the most even word counts; ties prefer beat boundaries."""
    n = len(sentences)
    if n <= groups:
        return [[s] for s in sentences]
    counts = [_words(t) for t, _ in sentences]
    best: tuple[float, int, list[int]] | None = None

    def search(start: int, left: int, cuts: list[int]) -> None:
        nonlocal best
        if left == 1:
            bounds = [0, *cuts, n]
            sizes = [sum(counts[a:b]) for a, b in zip(bounds, bounds[1:])]
            off_boundary = sum(sentences[c - 1][1] == sentences[c][1] for c in cuts)
            key = (max(sizes) - min(sizes), off_boundary, cuts)
            if best is None or key[:2] < best[:2]:
                best = key
            return
        for cut in range(start + 1, n - left + 2):
            search(cut, left - 1, [*cuts, cut])

    search(0, groups, [])
    assert best is not None
    bounds = [0, *best[2], n]
    return [sentences[a:b] for a, b in zip(bounds, bounds[1:])]


def _fingerprint(path: str) -> bytes | None:
    try:
        with Image.open(path) as img:
            return img.convert("RGB").resize((16, 28)).tobytes()
    except (OSError, ValueError):
        return None


class _ImagePicker:
    """Hands out each illustration at most once and refuses near-identical pictures."""

    def __init__(self, images: list[str]) -> None:
        self.images = images
        self.used_paths: set[str] = set()
        self.used_prints: list[bytes] = []

    def take(self, beat_index: int) -> str | None:
        if beat_index >= len(self.images) or not self.images[beat_index]:
            return None
        path = self.images[beat_index]
        key = str(Path(path).resolve()) if Path(path).exists() else path
        if key in self.used_paths:
            return None
        fp = _fingerprint(path)
        if fp is not None and any(
            sum(abs(a - b) for a, b in zip(fp, other)) / len(fp) < DUPLICATE_DIFF for other in self.used_prints
        ):
            return None
        self.used_paths.add(key)
        if fp is not None:
            self.used_prints.append(fp)
        return path


def _one_beat_per_stage(script: LessonPackage) -> bool:
    """A script written as exactly one beat per arc stage, with a hook beat that already fits the hook rule."""
    return len(script.beats) == len(STAGES) and HOOK_MIN_WORDS <= _words(script.beats[0].narration) <= HOOK_MAX_WORDS


def reel_from_script(script: LessonPackage, scene_images: list[str], sources: list[str]) -> ReelSpec:
    beats = script.beats
    picker = _ImagePicker(scene_images)
    used_headlines: set[str] = set()

    def headline_for(beat_index: int, stage: Stage) -> str:
        label = (beats[beat_index].diagram_label or "").upper()
        if not label or label in used_headlines:
            label = STAGE_HEADLINE.get(stage, "")
        used_headlines.add(label)
        return label[:90]

    def scenes_for(text: str, beat_index: int, stage: Stage, headline: str) -> list[ReelScene]:
        image = picker.take(beat_index)
        return [
            ReelScene(
                kind="text", narration=piece, headline=headline, keywords=headline.split()[-1:],
                image=image if i == 0 else None, stage=stage, accent=STAGE_ACCENT[stage],
            )
            for i, piece in enumerate(_split_narration(text))
        ]

    hook_headline = script.topic if len(script.topic) <= MAX_HOOK_HEADLINE else script.concept
    if _one_beat_per_stage(script):
        # Beat i is stage i: every scene keeps its own narration, its own voiceover and its own illustration.
        scenes = scenes_for(beats[0].narration, 0, "curiosity", hook_headline.upper()[:90])
        for i, stage in enumerate(MIDDLE_STAGES, start=1):
            scenes += scenes_for(beats[i].narration, i, stage, headline_for(i, stage))
    else:
        scenes = _regrouped_scenes(beats, hook_headline, scenes_for, headline_for)

    # Payoff: the takeaway beat, closing on the call to action.
    last_index = len(beats) - 1
    scenes += scenes_for(beats[-1].narration, last_index, "payoff", headline_for(last_index, "payoff"))
    last = scenes[-1]
    last.kind = "cta"
    last.subtitle = "FOLLOW"
    if "follow" in re.findall(r"\w+", last.narration.lower()):
        last.cues = ["follow"]
    return ReelSpec(
        title=script.title, topic=script.topic[:200], scenes=scenes,
        sources=sources, hashtags=script.hashtags, voice=VOICE,
    )


def _regrouped_scenes(beats, hook_headline: str, scenes_for, headline_for) -> list[ReelScene]:
    """Scripts not written one beat per stage: sentences regrouped into curiosity + three middle stages."""
    # Curiosity: the hook beat's opening sentences, kept to 5-12 words. Extra hook sentences move on to context.
    flow = [(s, i) for i, beat in enumerate(beats[:-1]) for s in _sentences(beat.narration)]
    first, first_beat = flow.pop(0)
    if _words(first) > HOOK_MAX_WORDS:  # break a long opener at its last pause inside the word limit
        tokens = first.split()
        cut = max((i + 1 for i, tok in enumerate(tokens[:HOOK_MAX_WORDS]) if tok.endswith((",", ":", ";", "—", "-"))
                   and i + 1 >= HOOK_MIN_WORDS), default=None)
        if cut is not None:
            flow.insert(0, (" ".join(tokens[cut:]), first_beat))
            first = " ".join(tokens[:cut])
    hook_parts = [(first, first_beat)]
    while flow and _words(" ".join(t for t, _ in hook_parts)) < HOOK_MIN_WORDS \
            and _words(" ".join(t for t, _ in hook_parts)) + _words(flow[0][0]) <= HOOK_MAX_WORDS:
        hook_parts.append(flow.pop(0))
    scenes = scenes_for(" ".join(t for t, _ in hook_parts), 0, "curiosity", hook_headline.upper()[:90])

    # Context -> discovery -> escalation: the middle sentences regrouped into three even, ordered scenes.
    # Too few sentences? Break the longest one at a natural pause (",", ":", ";", "—"); words stay the same.
    while 0 < len(flow) < len(MIDDLE_STAGES):
        longest = max(range(len(flow)), key=lambda k: _words(flow[k][0]))
        tokens = flow[longest][0].split()
        cuts = [k + 1 for k, tok in enumerate(tokens[:-3]) if tok.endswith((",", ":", ";", "—")) and k + 1 >= 3]
        if not cuts:
            break
        cut = min(cuts, key=lambda k: abs(k - len(tokens) / 2))
        text, beat = flow[longest]
        flow[longest:longest + 1] = [(" ".join(tokens[:cut]), beat), (" ".join(tokens[cut:]), beat)]
    for stage, group in zip(MIDDLE_STAGES, _partition(flow, len(MIDDLE_STAGES))):
        beat_index = group[0][1]
        scenes += scenes_for(" ".join(t for t, _ in group), beat_index, stage, headline_for(beat_index, stage))
    return scenes

