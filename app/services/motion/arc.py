"""Editorial rules every reel is built and inspected against.

Emotional arc: curiosity -> context -> discovery -> escalation -> payoff.
Hook: 5-12 words, 3-5 seconds on screen. Narration: 140-160 words per minute.
No background image is ever shown in two scenes.
"""

from typing import Literal

Stage = Literal["curiosity", "context", "discovery", "escalation", "payoff"]
STAGES: tuple[Stage, ...] = ("curiosity", "context", "discovery", "escalation", "payoff")

HOOK_MIN_WORDS, HOOK_MAX_WORDS = 5, 12
HOOK_MIN_SECONDS, HOOK_MAX_SECONDS = 3.0, 5.0
MIN_WPM, TARGET_WPM, MAX_WPM = 140, 150, 160

# Accent colour, camera push-in multiplier and music level for each stage. Energy climbs from context to
# escalation, the peak, then settles for the payoff.
STAGE_ACCENT: dict[str, str] = {
    "curiosity": "#B18CFF",   # violet: a question in the air
    "context": "#3DDCFF",     # cool cyan: calm explanation
    "discovery": "#B8FF3D",   # lime: the reveal
    "escalation": "#FF4D6D",  # hot red: the stakes / the catch
    "payoff": "#FFC53D",      # warm gold: resolution
}
STAGE_PUSH: dict[str, float] = {"curiosity": 1.3, "context": 0.6, "discovery": 1.0, "escalation": 1.9, "payoff": 0.8}
STAGE_MUSIC: dict[str, float] = {"curiosity": 0.85, "context": 0.6, "discovery": 0.85, "escalation": 1.15, "payoff": 0.95}


def default_stages(count: int) -> list[Stage]:
    """Stages for a reel written without them: first is curiosity, last is payoff, the middle splits in three."""
    if count <= 0:
        return []
    if count == 1:
        return ["curiosity"]
    middle = count - 2
    out: list[Stage] = ["curiosity"]
    for i in range(middle):
        out.append(("context", "discovery", "escalation")[min(2, i * 3 // middle)])
    out.append("payoff")
    return out
