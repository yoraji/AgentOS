"""Supersampled drawing surface, easing curves and font loading for the motion renderer."""

import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings

WIDTH, HEIGHT = 1080, 1920
Color = tuple[int, ...]

_FALLBACK_FONTS = (
    "C:/Windows/Fonts/seguibl.ttf",
    "C:/Windows/Fonts/ariblk.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def progress(t: float, start: float, duration: float) -> float:
    return clamp((t - start) / duration)


def ease_out(x: float) -> float:
    return 1 - (1 - clamp(x)) ** 3


def ease_in_out(x: float) -> float:
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_back(x: float, overshoot: float = 1.9) -> float:
    """Ease out with overshoot: the 'pop'."""
    x = clamp(x) - 1
    return 1 + (overshoot + 1) * x**3 + overshoot * x**2


def impulse(t: float, at: float, decay: float = 7.0) -> float:
    return math.exp(-decay * (t - at)) if t >= at else 0.0


def hex_rgb(value: str) -> Color:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def mix(a: Color, b: Color, x: float) -> Color:
    x = clamp(x)
    return tuple(round(p + (q - p) * x) for p, q in zip(a[:3], b[:3]))


@lru_cache(maxsize=1)
def _font_path() -> str:
    for candidate in (get_settings().font_black_path, *map(Path, _FALLBACK_FONTS)):
        if Path(candidate).exists():
            return str(candidate)
    raise RuntimeError("No bold font found for the motion renderer; set FONT_BLACK_PATH")


@lru_cache(maxsize=512)
def font(px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_font_path(), px)


@lru_cache(maxsize=512)
def text_width(text: str, size: int) -> float:
    return font(size).getlength(text)


class Canvas:
    """Logical 1080x1920 coordinates drawn at ``ss`` times the resolution, with a camera."""

    def __init__(self, image: Image.Image, ss: int) -> None:
        self.ss = ss
        self.draw = ImageDraw.Draw(image, "RGBA")
        self.zoom, self.dx, self.dy = 1.0, 0.0, 0.0

    def camera(self, zoom: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> None:
        self.zoom, self.dx, self.dy = zoom, dx, dy

    def _pt(self, x: float, y: float) -> tuple[float, float]:
        return (
            ((x - WIDTH / 2) * self.zoom + WIDTH / 2 + self.dx) * self.ss,
            ((y - HEIGHT / 2) * self.zoom + HEIGHT / 2 + self.dy) * self.ss,
        )

    def _len(self, v: float) -> float:
        return v * self.zoom * self.ss

    def ellipse(self, x: float, y: float, rx: float, ry: float, fill: Color) -> None:
        if rx <= 0 or ry <= 0:
            return
        px, py = self._pt(x, y)
        a, b = self._len(rx), self._len(ry)
        self.draw.ellipse((px - a, py - b, px + a, py + b), fill=fill)

    def circle(self, x: float, y: float, r: float, fill: Color) -> None:
        self.ellipse(x, y, r, r, fill)

    def ring(self, x: float, y: float, r: float, width: float, color: Color) -> None:
        self.arc(x, y, r, width, 0, 360, color)

    def arc(self, x: float, y: float, r: float, width: float, start: float, end: float, color: Color) -> None:
        if r <= 0 or width <= 0 or end <= start:
            return
        px, py = self._pt(x, y)
        a = self._len(r)
        self.draw.arc((px - a, py - a, px + a, py + a), start, end, fill=color, width=max(1, round(self._len(width))))

    def line(self, points: list[tuple[float, float]], width: float, color: Color) -> None:
        self.draw.line([self._pt(*p) for p in points], fill=color, width=max(1, round(self._len(width))), joint="curve")

    def polygon(self, points: list[tuple[float, float]], fill: Color) -> None:
        self.draw.polygon([self._pt(*p) for p in points], fill=fill)

    def pill(self, x: float, y: float, w: float, h: float, fill: Color) -> None:
        if w <= 0 or h <= 0:
            return
        x0, y0 = self._pt(x - w / 2, y - h / 2)
        x1, y1 = self._pt(x + w / 2, y + h / 2)
        self.draw.rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) / 2, fill=fill)

    def text(self, x: float, y: float, text: str, size: float, fill: Color,
             stroke: float = 0.0, stroke_fill: Color = (6, 8, 22)) -> None:
        px = round(self._len(size))
        if px < 4 or not text:
            return
        self.draw.text(
            self._pt(x, y), text, font=font(px), fill=fill, anchor="mm",
            stroke_width=round(self._len(stroke)), stroke_fill=stroke_fill,
        )

    def label(self, x: float, y: float, text: str, size: float, fill: Color, ink: Color, scale: float) -> None:
        """Pill with text that pops in with ``scale``."""
        if scale <= 0.02:
            return
        width = text_width(text, round(size)) + size * 1.5
        self.pill(x, y, width * scale, size * 1.75 * scale, fill)
        self.text(x, y - size * 0.04, text, size * scale, ink)
