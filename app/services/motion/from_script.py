"""Converts an approved pipeline script into a ReelSpec, reusing its illustrations as backdrops."""

import re
import textwrap

from app.schemas import LessonBeatType, LessonPackage
from app.services.motion.spec import ReelScene, ReelSpec

VOICE = "Microsoft Zira Desktop"  # Falls back to the system default voice when not installed.
MAX_NARRATION = 400
MAX_HOOK_HEADLINE = 60


def _split_narration(text: str) -> list[str]:
    """Whole sentences packed into scene-sized pieces; the approved wording is never changed."""
    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        for part in textwrap.wrap(sentence, MAX_NARRATION):
            if pieces and len(pieces[-1]) + 1 + len(part) <= MAX_NARRATION:
                pieces[-1] += f" {part}"
            else:
                pieces.append(part)
    return pieces


def reel_from_script(script: LessonPackage, scene_images: list[str], sources: list[str]) -> ReelSpec:
    scenes: list[ReelScene] = []
    for i, beat in enumerate(script.beats):
        if beat.beat_type is LessonBeatType.HOOK:
            headline = script.topic if len(script.topic) <= MAX_HOOK_HEADLINE else script.concept
        else:
            headline = beat.diagram_label or ""
        scenes.extend(
            ReelScene(
                kind="text",
                narration=piece,
                headline=headline.upper()[:90],
                keywords=headline.upper().split()[-1:],
                image=scene_images[i] if i < len(scene_images) else None,
            )
            for piece in _split_narration(beat.narration)
        )
    last = scenes[-1]
    last.kind = "cta"
    last.subtitle = "FOLLOW"
    if "follow" in re.findall(r"\w+", last.narration.lower()):
        last.cues = ["follow"]
    return ReelSpec(
        title=script.title, topic=script.topic[:200], scenes=scenes,
        sources=sources, hashtags=script.hashtags, voice=VOICE,
    )
