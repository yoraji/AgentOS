"""Draws one frame of a reel for any point in time. Pure function of (timeline, t)."""

import math
import random
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageStat

from app.services.motion import characters as ch
from app.services.motion.canvas import (
    HEIGHT, WIDTH, Canvas, Color, clamp, ease_back, ease_in_out, ease_out, hex_rgb, impulse, mix, progress, text_width,
)
from app.services.motion.arc import STAGE_PUSH
from app.services.motion.captions import group_captions
from app.services.motion.timeline import TimedScene, Timeline, Word

WHITE: Color = (255, 255, 255)
INK: Color = (8, 9, 26)
GREY: Color = (92, 98, 124)
OCTOPUS: Color = (255, 92, 108)
CX = WIDTH / 2
CAPTION_Y = 1440
WIPE_OUT = 0.16
WIPE_IN = 0.26


# --- Background -----------------------------------------------------------------------------

def _background(t: float, accent: Color, size: tuple[int, int]) -> Image.Image:
    """Moving light, painted tiny and upscaled, so it is soft and cheap."""
    w, h = 108, 192
    base = Image.new("RGB", (1, h))
    top, bottom = mix((10, 14, 44), accent, 0.16), (5, 5, 18)
    for y in range(h):
        base.putpixel((0, y), mix(top, bottom, y / h))
    base = base.resize((w, h))
    light = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(light)
    for k in range(4):
        x = 10 + k * 30 + 9 * math.sin(t * 0.5 + k * 1.9)
        strength = 0.15 + 0.07 * math.sin(t * 0.9 + k * 2.3)
        d.polygon([(x, -10), (x + 9, -10), (x + 30, 150), (x - 8, 150)], fill=mix((0, 0, 0), accent, strength))
    bx, by = 54 + 20 * math.sin(t * 0.7), 92 + 14 * math.cos(t * 0.6)
    d.ellipse((bx - 36, by - 36, bx + 36, by + 36), fill=mix((0, 0, 0), accent, 0.34))
    light = light.filter(ImageFilter.GaussianBlur(13))
    return ImageChops.add(base, light).resize(size, Image.Resampling.BICUBIC)


@lru_cache(maxsize=1)
def _bubbles() -> list[tuple[float, float, float, float]]:
    rng = random.Random(11)
    return [(rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT), rng.uniform(3, 15), rng.uniform(60, 210)) for _ in range(38)]


def _draw_bubbles(c: Canvas, t: float) -> None:
    for i, (x, y, r, speed) in enumerate(_bubbles()):
        yy = (y - t * speed) % (HEIGHT + 60) - 30
        xx = x + 16 * math.sin(t * 1.4 + i)
        c.circle(xx, yy, r, (255, 255, 255, 26))
        c.circle(xx - r * 0.3, yy - r * 0.3, r * 0.3, (255, 255, 255, 95))


# Colour grade per arc stage: (target brightness 0-1, target saturation 0-1, contrast, tint, tint amount).
# Each illustration is normalised toward its stage's look, so the arc reads the same whatever the art is.
_GRADES = {
    "curiosity": (0.34, 0.45, 1.05, (177, 140, 255), 0.08),
    "context": (0.30, 0.32, 0.92, (61, 220, 255), 0.06),
    "discovery": (0.40, 0.50, 1.08, (184, 255, 61), 0.07),
    "escalation": (0.40, 0.68, 1.28, (255, 77, 109), 0.14),
    "payoff": (0.38, 0.48, 1.02, (255, 197, 61), 0.10),
}


@lru_cache(maxsize=4)
def _load_image(path: str, stage: str | None = None) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    grade = _GRADES.get(stage or "")
    if grade is None:
        return image
    brightness, saturation, contrast, tint, amount = grade
    stats = ImageStat.Stat(image.convert("L"))
    current_b = max(0.05, stats.mean[0] / 255)
    current_s = max(0.05, ImageStat.Stat(image.convert("HSV")).mean[1] / 255)
    image = ImageEnhance.Brightness(image).enhance(clamp(brightness / current_b, 0.6, 1.8))
    image = ImageEnhance.Color(image).enhance(clamp(saturation / current_s, 0.5, 2.0))
    image = ImageEnhance.Contrast(image).enhance(contrast)
    return Image.blend(image, Image.new("RGB", image.size, tint), amount)


def _backdrop(path: str, drift: float, size: tuple[int, int], stage: str | None = None) -> Image.Image:
    """Illustration filling the frame, slowly panning and zooming, darkened behind the type."""
    image = _load_image(path, stage)
    zoom = 1.04 + 0.12 * clamp(drift)
    scale = min(image.width / WIDTH, image.height / HEIGHT) / zoom
    w, h = WIDTH * scale, HEIGHT * scale
    x, y = (image.width - w) * (0.3 + 0.4 * clamp(drift)), (image.height - h) / 2
    frame = image.resize(size, Image.Resampling.BICUBIC, box=(x, y, x + w, y + h))
    return Image.composite(frame, Image.new("RGB", size, INK), _shade(size))


@lru_cache(maxsize=1)
def _shade(size: tuple[int, int]) -> Image.Image:
    column = Image.new("L", (1, 64))
    for y in range(64):
        column.putpixel((0, y), round(235 - 150 * clamp((y / 63 - 0.42) / 0.22)))
    return column.resize(size, Image.Resampling.BICUBIC)


# --- Type -----------------------------------------------------------------------------------

def _wrap(words: list[str], size: int, max_width: float) -> list[list[str]]:
    lines: list[list[str]] = [[]]
    for word in words:
        if lines[-1] and text_width(" ".join([*lines[-1], word]), size) > max_width:
            lines.append([])
        lines[-1].append(word)
    return lines


def _headline(c: Canvas, scene: TimedScene, t: float, y: float = 330, size: int = 124, delay: float = 0.05) -> None:
    """Words slam in one after another; keywords take the accent color."""
    words = scene.spec.headline.split()
    if not words:
        return
    while len(lines := _wrap(words, size, 930)) > 2 or max(text_width(" ".join(ln), size) for ln in lines) > 930:
        size -= 6
    accent = hex_rgb(scene.accent)
    keywords = {k.upper() for k in scene.spec.keywords}
    space = text_width(" ", size)
    index = 0
    for row, line in enumerate(lines):
        x = CX - text_width(" ".join(line), size) / 2
        yy = y + (row - (len(lines) - 1) / 2) * size * 1.12
        for word in line:
            w = text_width(word, size)
            p = progress(t, scene.start + delay + index * 0.09, 0.30)
            if p > 0:
                is_key = word.strip("?!.,").upper() in keywords
                s = ease_back(p) * (1 + (0.035 * math.sin((t - scene.start) * 5) if is_key else 0))
                drop = (1 - ease_out(p)) * 90
                c.text(x + w / 2, yy + drop + 9, word, size * s, (4, 5, 16), stroke=9, stroke_fill=(4, 5, 16))
                c.text(x + w / 2, yy + drop, word, size * s, accent if is_key else WHITE, stroke=7, stroke_fill=INK)
            x += w + space
            index += 1


def caption_chunks(words: list[Word], max_words: int = 3, max_chars: int = 17, end: float | None = None) -> list[list[Word]]:
    return group_captions(words, lambda w: w.text, lambda w: w.start, max_words, max_chars, end)


def _captions(c: Canvas, scene: TimedScene, t: float) -> None:
    active = None
    for chunk in caption_chunks(scene.words, end=scene.end - WIPE_OUT):
        if chunk[0].start <= t:
            active = chunk
    if not active or t > scene.end - WIPE_OUT:
        return
    size = 80
    texts = [w.text.upper().rstrip(".,") for w in active]
    while text_width(" ".join(texts), size) > 900:
        size -= 4
    pop = 0.82 + 0.18 * ease_back(progress(t, active[0].start, 0.16))
    space = text_width(" ", size)
    x = CX - text_width(" ".join(texts), size) * pop / 2
    # The flood fills the frame with the accent color, so highlight in yellow there.
    highlight = (255, 225, 77) if scene.spec.kind == "flood" else hex_rgb(scene.accent)
    for i, (word, text) in enumerate(zip(active, texts)):
        w = text_width(text, size) * pop
        following = active[i + 1].start if i + 1 < len(active) else float("inf")
        speaking = word.start <= t < following
        bump = 1.0 + (0.10 * impulse(t, word.start, 6) if speaking else 0)
        c.text(x + w / 2, CAPTION_Y, text, size * pop * bump, highlight if speaking else WHITE,
               stroke=11, stroke_fill=INK)
        x += w + space * pop


# --- Scenes ---------------------------------------------------------------------------------

def _cue(scene: TimedScene, index: int, default: float = 0.5) -> float:
    if index < len(scene.cues):
        return scene.cues[index]
    return scene.start + (scene.end - scene.start) * default


def _hook(c: Canvas, scene: TimedScene, t: float) -> None:
    local = t - scene.start
    cue = _cue(scene, 0)
    if scene.spec.mascot:
        # Rushes at the camera from below, so even the first frame is moving.
        enter = ease_back(clamp(local / 0.55 + 0.30), 1.6)
        hit = impulse(t, cue, 3.0)
        ch.draw_octopus(
            c, CX, 1650 - 770 * enter, 0.75 + 0.45 * enter + 0.10 * hit, t, OCTOPUS,
            look=(0.5 * math.sin(t * 1.7), 0.2), signal=ease_out(progress(t, cue, 0.3)),
            surprise=clamp(hit * 1.4), squash=math.sin(local * 9) * math.exp(-local * 2.5) + 0.5 * hit, energy=1.25,
        )
    _headline(c, scene, t, delay=-0.12)


@lru_cache(maxsize=1)
def _network() -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    rng = random.Random(5)
    nodes: list[tuple[float, float]] = []
    while len(nodes) < 62:
        p = (rng.uniform(30, WIDTH - 30), rng.uniform(170, 1330))
        if all(math.dist(p, q) > 92 for q in nodes):
            nodes.append(p)
    edges = [(i, j) for i in range(len(nodes)) for j in range(i) if math.dist(nodes[i], nodes[j]) < 185]
    return nodes, edges


def _counter(c: Canvas, scene: TimedScene, t: float) -> None:
    accent = hex_rgb(scene.accent)
    spec = scene.spec
    cue = _cue(scene, 0)
    grow = ease_out(progress(t, scene.start, cue - scene.start))
    nodes, edges = _network()
    reach = 180 + 900 * grow
    wobble = [(x + 10 * math.sin(t * 1.3 + i), y + 10 * math.cos(t * 1.1 + i * 2)) for i, (x, y) in enumerate(nodes)]
    lit = [math.dist(p, (CX, 800)) < reach for p in nodes]
    for k, (i, j) in enumerate(edges):
        if lit[i] and lit[j]:
            c.line([wobble[i], wobble[j]], 3, (*accent, 70))
            f = (t * 1.5 + k * 0.37) % 1.0
            if k % 2 == 0:
                (x0, y0), (x1, y1) = wobble[i], wobble[j]
                c.circle(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, 6, (255, 255, 255, 230))
    for i, (x, y) in enumerate(wobble):
        if lit[i]:
            fire = max(0.0, math.sin(t * 5 + i * 1.7)) ** 5
            c.circle(x, y, 12 + 16 * fire, (*accent, 55))
            c.circle(x, y, 8 + 5 * fire, mix(accent, WHITE, fire))
    for delay in (0.0, 0.12):
        p = progress(t, cue + delay, 0.7)
        if 0 < p < 1:
            c.ring(CX, 790, 160 + 720 * ease_out(p), 26 * (1 - p), (*accent, round(230 * (1 - p))))
    value = (spec.value or 0) * grow
    text = f"{spec.value_prefix}{value:,.0f}{spec.value_suffix}"
    size = 300.0
    while text_width(f"{spec.value_prefix}{spec.value or 0:,.0f}{spec.value_suffix}", round(size)) > 880:
        size -= 10
    size *= (0.72 + 0.28 * grow) * (1 + 0.16 * impulse(t, cue, 6))
    c.text(CX, 792, text, size, (4, 5, 16), stroke=20, stroke_fill=(4, 5, 16))
    c.text(CX, 780, text, size, WHITE, stroke=14, stroke_fill=INK)
    label_in = ease_back(progress(t, scene.start + 0.25, 0.3))
    c.text(CX, 1000, spec.value_label, 96 * label_in, accent, stroke=10, stroke_fill=INK)
    if spec.subtitle and len(scene.cues) > 1:
        c.label(CX, 1175, spec.subtitle, 50, WHITE, INK, ease_back(progress(t, scene.cues[1] - 0.12, 0.3)))


def _split(c: Canvas, scene: TimedScene, t: float) -> None:
    accent = hex_rgb(scene.accent)
    spec = scene.spec
    cue, cue2 = _cue(scene, 0), _cue(scene, 1, 0.8)
    fraction = spec.fraction or 0.5
    x, y, r = CX, 850, 400 * ease_back(progress(t, scene.start + 0.05, 0.4), 1.2)
    sweep = ease_in_out(progress(t, cue, max(0.5, cue2 - cue)))
    c.ring(x, y, r, 50, (255, 255, 255, 34))
    c.arc(x, y, r, 50, -90, -90 + 360 * fraction * sweep, accent)
    if 0 < sweep:
        a = math.radians(-90 + 360 * fraction * sweep)
        c.circle(x + math.cos(a) * (r - 25), y + math.sin(a) * (r - 25), 38 + 5 * math.sin(t * 12), WHITE)
    if spec.mascot:
        pop = ease_back(progress(t, scene.start + 0.08, 0.4))
        before = clamp((cue - t) / 0.2)
        ch.draw_octopus(
            c, x, y - 70, 0.98 * pop, t, OCTOPUS, signal=ease_out(progress(t, cue, 0.4)),
            look=(0.8 * math.sin(t * 2.2) * before, -0.5 * before + 0.8 * (1 - before)),
            squash=0.5 * impulse(t, cue2, 5), energy=1.15,
        )
    if spec.split_label:
        c.label(CX, 1290, spec.split_label, 62, accent, INK, ease_back(progress(t, cue, 0.3)))
    _headline(c, scene, t, y=290, size=100)


def _arm(c: Canvas, scene: TimedScene, t: float) -> None:
    """A lone arm explores, touches something sharp on the cue, and snaps back."""
    accent = hex_rgb(scene.accent)
    cue = _cue(scene, 0)
    ux, uy = 800.0, 800.0
    reach = ease_in_out(progress(t, scene.start + 0.2, cue - scene.start - 0.2))
    recoil = ease_back(progress(t, cue + 0.05, 0.32), 1.4) if t > cue + 0.05 else 0.0
    alarm = impulse(t, cue, 2.6)
    ch.draw_urchin(c, ux, uy, 92, t, (126, 70, 190), alarm)

    def blend(a: float, b: float, back: float) -> float:
        v = a + (b - a) * reach
        return v + (back - v) * recoil

    sway = math.sin(t * 2.4) * 26 * (1 - 0.6 * reach) + math.sin(t * 34) * 9 * alarm
    p0 = (-130.0, 1500.0)  # rooted off-screen
    p1 = (blend(90, 180, 20) + sway, blend(960, 820, 1080))
    p2 = (blend(290, 500, 400) - sway, blend(660, 620, 830) + sway)
    p3 = (blend(420, 668, 330) + sway * 0.6, blend(940, 742, 1180) + sway * 0.4)
    path = []
    n = 46
    for k in range(n):
        q = k / (n - 1)
        m = 1 - q
        w0, w1, w2, w3 = m**3, 3 * m * m * q, 3 * m * q * q, q**3
        ripple = math.sin(q * 9 - t * 5) * 13 * q
        path.append((w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0] + ripple,
                     w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1] + ripple))
    ch.draw_tentacle(c, path, 96, 20, mix(OCTOPUS, WHITE, 0.5 * alarm), 9, 1, t, 0.55 + 0.45 * alarm)

    p = progress(t, cue, 0.55)
    if 0 < p < 1:
        hx, hy = 690, 745
        for k in range(12):
            a = k / 12 * 2 * math.pi
            r0, r1 = 50 + 230 * ease_out(p), 100 + 290 * ease_out(p)
            c.line([(hx + math.cos(a) * r0, hy + math.sin(a) * r0), (hx + math.cos(a) * r1, hy + math.sin(a) * r1)],
                   15 * (1 - p), accent)
    if t > cue:
        pop = ease_back(progress(t, cue, 0.25))
        c.text(880, 560 + 8 * math.sin(t * 30) * alarm, "!", 250 * pop, accent, stroke=14, stroke_fill=INK)
    if scene.spec.subtitle:
        flicker = 1.0 if math.sin(t * 11) > -0.6 else 0.55
        c.label(CX, 520, scene.spec.subtitle, 42, mix(INK, (255, 70, 80), flicker), WHITE,
                ease_back(progress(t, scene.start + 0.5, 0.3)))
    _headline(c, scene, t, y=320, size=110)


def _heartbeat(t: float) -> float:
    """Lub-dub."""
    q = (t * 1.35) % 1.0
    return math.exp(-((q - 0.10) / 0.05) ** 2) + 0.6 * math.exp(-((q - 0.30) / 0.05) ** 2)


_ICONS = {
    "heart": ch.draw_heart, "drop": ch.draw_drop, "star": ch.draw_star, "bolt": ch.draw_bolt, "sucker": ch.draw_sucker,
}


def _icons(c: Canvas, scene: TimedScene, t: float) -> None:
    accent = hex_rgb(scene.accent)
    spec = scene.spec
    count = max(1, spec.icon_count)
    swim, stop = _cue(scene, 0), _cue(scene, 1, 0.8)
    color = hex_rgb(spec.icon_color) if spec.icon_color else accent
    if spec.mascot:
        p = progress(t, swim - 0.35, 1.9)
        if p > 0:
            jet = 0.5 + 0.5 * math.sin(t * 9)
            ch.draw_octopus(c, -220 + 1520 * p, 600 + 30 * math.sin(p * 9), 0.62, t * 1.6, OCTOPUS, look=(0.9, 0),
                            stream=0.35 + 0.65 * jet, squash=0.55 * jet - 0.35, energy=1.5)
    spacing = min(320.0, 960.0 / count)
    for i in range(count):
        pop = ease_back(progress(t, scene.start + 0.15 + i * 0.16, 0.35))
        if pop <= 0:
            continue
        x = CX + (i - (count - 1) / 2) * spacing
        stopped = spec.icon_stop_index == i and t >= stop
        dead = ease_out(progress(t, stop, 0.25)) if stopped else 0.0
        beat = _heartbeat(t - i * 0.11) * (1 - dead)
        size = min(125.0, spacing * 0.40) * (1.12 if spec.icon_stop_index == i else 1.0) * pop * (1 + 0.17 * beat)
        shake = math.sin(t * 60) * 14 * impulse(t, stop, 6) if stopped else 0.0
        if beat > 0.2:
            c.circle(x, 925, size * 1.45, (*color, round(50 * beat)))
        _ICONS[spec.icon or "heart"](c, x + shake, 925, size, mix(color, GREY, dead))
        if i < len(spec.icon_labels):
            c.text(x, 1100, spec.icon_labels[i], 46 * clamp(pop), mix(WHITE, GREY, dead), stroke=6, stroke_fill=INK)
        # Scrolling pulse trace that flatlines with the heart.
        trace = []
        half = spacing * 0.40
        for k in range(45):
            q = k / 44
            at = t - (1 - q) * 1.2
            level = 0.0 if spec.icon_stop_index == i and at >= stop else _heartbeat(at - i * 0.11)
            trace.append((x - half + 2 * half * q, 1205 - 52 * level + 16 * max(0.0, level - 0.5)))
        c.line(trace, 7, mix(color, (255, 70, 80) if stopped else WHITE, 0.6))
        c.circle(*trace[-1], 10, WHITE)
        if stopped:
            c.label(x, 760, spec.stop_label, 48, WHITE, (210, 30, 50), ease_back(progress(t, stop, 0.25)))
    _headline(c, scene, t, y=320, size=150)


def _flood(c: Canvas, scene: TimedScene, t: float) -> None:
    """A red drop turns the accent color on the cue and floods the frame."""
    accent = hex_rgb(scene.accent)
    cue, cue2 = _cue(scene, 0), _cue(scene, 1, 0.75)
    turn = ease_out(progress(t, cue, 0.35))
    rise = ease_in_out(progress(t, cue, 1.5))
    color = mix((232, 38, 58), accent, turn)
    if rise > 0:
        for layer, (shade, offset) in enumerate(((0.55, -46), (0.32, 0), (0.12, 46))):
            level = HEIGHT + 120 - (HEIGHT - 560) * rise + offset
            surface = [
                (x, level + 30 * math.sin(x * 0.008 + t * (2.6 + layer * 0.5) + layer * 2) + 14 * math.sin(x * 0.019 - t * 3))
                for x in range(-60, WIDTH + 61, 20)
            ]
            c.polygon([*surface, (WIDTH + 60, HEIGHT + 80), (-60, HEIGHT + 80)], mix(accent, INK, shade))
        for i, (bx, by, r, speed) in enumerate(_bubbles()):
            depth = (by + t * -speed * 1.7) % 1400
            if depth < 1250 * rise - 60:
                c.circle(bx + 14 * math.sin(t * 2 + i), HEIGHT - depth, r * 1.2, (255, 255, 255, 60))
    enter = ease_back(progress(t, scene.start, 0.4))
    r = 205 * enter * (1 + 0.05 * math.sin(t * 6) + 0.28 * impulse(t, cue, 5))
    ch.draw_drop(c, CX, 830 + 10 * math.sin(t * 2.5), r, color)
    p = progress(t, cue, 0.7)
    if 0 < p < 1:
        for k in range(16):
            a = k / 16 * 2 * math.pi + 0.2
            d = 200 + 520 * ease_out(p)
            c.circle(CX + math.cos(a) * d, 830 + math.sin(a) * d + 260 * p * p, 30 * (1 - p), accent)
    if turn > 0:
        c.text(CX + 26, 870, "Cu" if t >= cue2 else "", 135 * ease_back(progress(t, cue2, 0.3)), WHITE)
    if scene.spec.subtitle:
        c.label(CX, 1200, scene.spec.subtitle, 56, WHITE, mix(accent, INK, 0.55), ease_back(progress(t, cue2, 0.3)))
    _headline(c, scene, t, y=330, size=132, delay=max(0.05, cue - scene.start - 0.05))


def _text(c: Canvas, scene: TimedScene, t: float) -> None:
    if scene.spec.mascot:
        ch.draw_octopus(c, CX, 950, 1.05 * ease_back(progress(t, scene.start, 0.4)), t, OCTOPUS)
    y = 1180 if scene.spec.image else 380 if scene.spec.mascot else 820  # Keep faces in the art clear.
    _headline(c, scene, t, y=y, size=110 if scene.spec.image else 130)
    if scene.spec.subtitle:
        c.label(CX, 1250, scene.spec.subtitle, 50, hex_rgb(scene.accent), INK, ease_back(progress(t, scene.start + 0.5, 0.3)))


def _cta(c: Canvas, scene: TimedScene, t: float) -> None:
    accent = hex_rgb(scene.accent)
    spec = scene.spec
    labels = spec.icon_labels
    follow = _cue(scene, len(labels), 0.75)
    if spec.mascot:
        hits = sum(impulse(t, _cue(scene, i), 5) for i in range(len(labels)))
        ch.draw_octopus(c, CX, 850, 0.92 * ease_back(progress(t, scene.start, 0.4)), t, OCTOPUS,
                        look=(0.3 * math.sin(t * 2), 0.1), squash=0.5 * min(1.0, hits), energy=1.2,
                        wave_arm=ease_in_out(progress(t, follow - 0.3, 0.4)))
    colors = [(255, 77, 109), (61, 139, 255), (184, 255, 61)]
    spots = [(250, 590), (850, 585), (300, 1130)]
    for i, label in enumerate(labels[:3]):
        pop = ease_back(progress(t, _cue(scene, i) - 0.05, 0.3))
        x, y = spots[i]
        c.label(x, y + 9 * math.sin(t * 2.6 + i * 2), label, 44, colors[i], INK if i == 2 else WHITE, pop)
    pop = ease_back(progress(t, follow - 0.08, 0.3))
    if pop > 0:
        p = ((t - follow) * 1.2) % 1.0
        c.pill(CX, 1275, 470 + 110 * p, 150 + 110 * p, (*accent, round(110 * (1 - p))))
        c.label(CX, 1275, f"+ {spec.subtitle or 'FOLLOW'}", 78, WHITE, INK, pop * (1 + 0.04 * math.sin(t * 8)))
    _headline(c, scene, t, y=1060 if spec.image else 320, size=110)


_SCENES = {
    "hook": _hook, "counter": _counter, "split": _split, "arm": _arm,
    "icons": _icons, "flood": _flood, "text": _text, "cta": _cta,
}


# --- Frame ----------------------------------------------------------------------------------

def render_frame(timeline: Timeline, t: float, ss: int = 2) -> Image.Image:
    index = next((i for i, s in enumerate(timeline.scenes) if t < s.end), len(timeline.scenes) - 1)
    scene = timeline.scenes[index]
    accent = hex_rgb(scene.accent)
    size = (WIDTH * ss, HEIGHT * ss)
    drift = (t - scene.start) / max(0.1, scene.end - scene.start)
    frame = _backdrop(scene.spec.image, drift, size, scene.stage) if scene.spec.image else _background(t, accent, size)
    c = Canvas(frame, ss)

    # Slow push-in, plus a punch and shake on every cue.
    # Camera energy follows the emotional arc: calm context, a building push, a pulsing escalation.
    push = STAGE_PUSH.get(scene.stage, 1.0)
    pulse = 0.025 * max(0.0, math.sin(t * math.tau * 1.6)) ** 3 if scene.stage == "escalation" else 0.0
    punch = min(1.0, sum(impulse(t, cue, 7) for cue in scene.cues))
    c.camera(1 + 0.045 * push * drift + pulse + 0.035 * punch, 11 * punch * math.sin(t * 71), 11 * punch * math.cos(t * 83))
    _draw_bubbles(c, t)
    _SCENES[scene.spec.kind](c, scene, t)
    c.camera()
    _captions(c, scene, t)

    # Circle wipe: the next accent color grows over the old scene, then opens onto the new one.
    reach = math.hypot(WIDTH, HEIGHT) / 2 + 20
    if index + 1 < len(timeline.scenes) and t > scene.end - WIPE_OUT:
        p = progress(t, scene.end - WIPE_OUT, WIPE_OUT)
        c.circle(CX, HEIGHT / 2, reach * p * p, hex_rgb(timeline.scenes[index + 1].accent))
    elif index > 0 and t < scene.start + WIPE_IN:
        hole = reach * ease_in_out((t - scene.start) / WIPE_IN)
        c.ring(CX, HEIGHT / 2, reach + 40, reach + 40 - hole, accent)
    return frame.reduce(ss) if ss > 1 else frame
