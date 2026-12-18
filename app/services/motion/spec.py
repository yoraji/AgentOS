"""Reel specification: a short, scene-by-scene script for the motion-graphics renderer."""

from typing import Literal

from pydantic import BaseModel, Field

from app.services.motion.arc import Stage

SceneKind = Literal["hook", "counter", "split", "icons", "arm", "flood", "text", "cta"]
IconKind = Literal["heart", "sucker", "drop", "bolt", "star"]


class ReelScene(BaseModel):
    kind: SceneKind
    narration: str = Field(min_length=2, max_length=400)
    headline: str = Field(default="", max_length=90)
    keywords: list[str] = Field(default_factory=list, description="Headline words drawn in the accent color")
    subtitle: str = Field(default="", max_length=140)
    cues: list[str] = Field(
        default_factory=list,
        description="Narration words, in spoken order, that trigger the scene's animation beats",
    )
    accent: str | None = Field(default=None, description="Hex color, e.g. #FF4D6D")
    mascot: Literal["octopus"] | None = None
    image: str | None = Field(default=None, description="Illustration file used as a moving backdrop (text and cta scenes)")
    stage: Stage | None = Field(default=None, description="Emotional-arc stage; inferred from position when omitted")
    # counter
    value: float | None = None
    value_prefix: str = ""
    value_suffix: str = ""
    value_label: str = ""
    # split (ring chart)
    fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    split_label: str = ""
    # icons
    icon: IconKind | None = None
    icon_count: int = Field(default=0, ge=0, le=6)
    icon_labels: list[str] = Field(default_factory=list)
    icon_color: str | None = None
    icon_stop_index: int | None = Field(default=None, description="Icon that stops/greys out mid-scene (twist beat)")
    stop_label: str = "STOPS"


class ReelSpec(BaseModel):
    title: str = Field(min_length=3, max_length=100)
    topic: str = Field(min_length=3, max_length=200)
    scenes: list[ReelScene] = Field(min_length=3, max_length=10)
    sources: list[str] = Field(default_factory=list)
    hashtags: list[str] = Field(default_factory=list)
    voice: str | None = Field(default=None, description="Windows voice name, e.g. 'Microsoft Zira Desktop'")
    voice_rate: int = Field(default=1, ge=-10, le=10)
    palette: list[str] = Field(default_factory=lambda: ["#FF4D6D", "#3DDCFF", "#B8FF3D", "#FFC53D", "#B18CFF"])
    music: bool = True
