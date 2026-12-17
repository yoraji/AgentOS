"""Procedurally animated drawings: octopus mascot, free tentacle, hearts, drops, urchin."""

import math

from app.services.motion.canvas import Canvas, Color, mix

INK: Color = (10, 10, 30)
WHITE: Color = (255, 255, 255)

Path2D = list[tuple[float, float]]


def draw_tentacle(c: Canvas, path: Path2D, r0: float, r1: float, color: Color, outline: float,
                  sucker_side: float, t: float = 0.0, signal: float = 0.0, phase: float = 0.0) -> None:
    """Tapered limb along ``path``. ``signal`` > 0 runs glowing nerve pulses down it."""
    n = len(path)
    radii = [r0 + (r1 - r0) * (k / (n - 1)) ** 0.85 for k in range(n)]
    for (x, y), r in zip(path, radii):
        c.circle(x, y, r + outline, INK)
    for (x, y), r in zip(path, radii):
        c.circle(x, y, r, color)
    light = mix(color, WHITE, 0.45)
    for k in range(3, n - 2, 2):
        (x0, y0), (x1, y1) = path[k - 1], path[k + 1]
        length = math.hypot(x1 - x0, y1 - y0) or 1.0
        nx, ny = -(y1 - y0) / length * sucker_side, (x1 - x0) / length * sucker_side
        r = radii[k]
        c.circle(path[k][0] + nx * r * 0.5, path[k][1] + ny * r * 0.5, r * 0.30, light)
    if signal > 0.02:
        for k in range(1, n - 1):
            wave = max(0.0, math.sin(t * 9.0 - k * 0.55 + phase)) ** 6
            glow = wave * signal
            if glow > 0.05:
                x, y = path[k]
                c.circle(x, y, radii[k] * (0.55 + 0.75 * glow), (255, 255, 170, round(95 * glow)))
                c.circle(x, y, radii[k] * 0.5 * glow + 2, (255, 255, 235, round(255 * glow)))


def _arm_path(x: float, y: float, direction: float, u: float, s: float, t: float, phase: float,
              energy: float, stream: float) -> Path2D:
    """Walk a chain of segments whose heading waves more toward the tip."""
    n = 27
    path = [(x, y)]
    for k in range(1, n):
        q = k / n
        wave = math.sin(t * 2.6 + phase - k * 0.27) * 0.75 * q * energy
        curl = u * 1.5 * q * q * (1 - stream)
        a = direction + wave * (1 - 0.6 * stream) - curl
        x += math.cos(a) * 13.5 * s
        y += math.sin(a) * 13.5 * s
        path.append((x, y))
    return path


def draw_octopus(c: Canvas, cx: float, cy: float, s: float, t: float, color: Color, *,
                 look: tuple[float, float] = (0.0, 0.0), signal: float = 0.0, surprise: float = 0.0,
                 squash: float = 0.0, energy: float = 1.0, stream: float = 0.0, wave_arm: float = 0.0) -> None:
    """``stream`` pulls the arms together (swimming), ``wave_arm`` raises the outer arm to wave hello."""
    cy += math.sin(t * 2.1) * 12 * s
    sx, sy = 1 + squash * 0.22, 1 - squash * 0.22
    dark = mix(color, INK, 0.30)
    outline = 7 * s

    order = [0, 7, 2, 5, 1, 6, 3, 4]
    for rank, i in enumerate(order):
        u = (i - 3.5) / 3.5
        bx = cx + u * 105 * s * sx * (1 - 0.35 * stream)
        by = cy + 95 * s * sy - abs(u) * 22 * s
        direction = math.pi / 2 - u * 1.12 * (1 - 0.85 * stream)
        if i == 7 and wave_arm > 0:
            direction += (-0.15 + 0.30 * math.sin(t * 8) - direction) * wave_arm
        path = _arm_path(bx, by, direction, u, s, t, i * 0.9, energy, stream)
        shade = mix(color, dark, 0.75 if rank < 4 else 0.12)
        draw_tentacle(c, path, 33 * s, 7 * s, shade, outline, 1 if u > 0 else -1, t, signal, i * 1.7)

    # Mantle + face, outlined as one silhouette.
    shapes = [(0, -125, 165, 190), (0, 35, 150, 100)]
    for pad, fill in ((outline, INK), (0, color)):
        for ox, oy, rx, ry in shapes:
            c.ellipse(cx + ox * s, cy + oy * s * sy, rx * s * sx + pad, ry * s * sy + pad, fill)
    shine = mix(color, WHITE, 0.35)
    c.ellipse(cx - 72 * s, cy - 215 * s * sy, 42 * s, 58 * s, shine)
    c.circle(cx - 118 * s, cy - 130 * s * sy, 13 * s, shine)
    for ox, oy, r in ((78, -215, 20), (112, -158, 14), (48, -258, 12)):
        c.circle(cx + ox * s, cy + oy * s * sy, r * s, dark)

    blink_pos = t % 2.9
    blink = 1.0 if blink_pos > 0.16 else abs(blink_pos - 0.08) / 0.08
    blink = max(blink, surprise)
    er = (50 + 12 * surprise) * s
    lx, ly = look
    for side in (-1, 1):
        ex, ey = cx + side * 70 * s * sx, cy - 5 * s
        c.ellipse(ex, ey, er + 6 * s, max(6 * s, er * blink + 6 * s), INK)
        if blink > 0.15:
            c.ellipse(ex, ey, er, er * blink, WHITE)
            px, py = ex + lx * 17 * s, ey + ly * 17 * s
            pr = (27 - 8 * surprise) * s
            c.ellipse(px, py, pr, pr * blink, INK)
            c.circle(px - 9 * s, py - 10 * s * blink, 9 * s * blink, WHITE)
        c.ellipse(cx + side * 118 * s, cy + 62 * s, 22 * s, 13 * s, mix(color, (255, 120, 150), 0.6))
    if surprise > 0.4:
        c.ellipse(cx, cy + 82 * s, 15 * s, 21 * s * surprise, INK)
    else:
        c.arc(cx, cy + 58 * s, 27 * s, 7 * s, 25, 155, INK)


def heart_points(x: float, y: float, size: float) -> Path2D:
    points = []
    for k in range(60):
        a = k / 60 * 2 * math.pi
        hx = 16 * math.sin(a) ** 3
        hy = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)
        points.append((x + hx * size / 16, y - hy * size / 16))
    return points


def draw_heart(c: Canvas, x: float, y: float, size: float, color: Color) -> None:
    c.polygon(heart_points(x, y, size * 1.09), INK)
    c.polygon(heart_points(x, y, size), color)
    c.ellipse(x - size * 0.45, y - size * 0.38, size * 0.17, size * 0.13, mix(color, WHITE, 0.6))


def draw_drop(c: Canvas, x: float, y: float, r: float, color: Color) -> None:
    for pad, fill in ((r * 0.07, INK), (0.0, color)):
        rr = r + pad
        points = []
        for k in range(64):
            a = k / 64 * 2 * math.pi
            pinch = math.sin(a / 2) ** 1.7
            points.append((x + rr * math.sin(a) * pinch, y - rr * 1.3 * math.cos(a) + rr * 0.1))
        c.polygon(points, fill)
    c.ellipse(x - r * 0.33, y + r * 0.5, r * 0.13, r * 0.25, mix(color, WHITE, 0.65))


def draw_star(c: Canvas, x: float, y: float, r: float, color: Color) -> None:
    c.polygon([
        (x + (r if k % 2 == 0 else r * 0.45) * math.sin(k * math.pi / 5),
         y - (r if k % 2 == 0 else r * 0.45) * math.cos(k * math.pi / 5)) for k in range(10)
    ], color)


def draw_bolt(c: Canvas, x: float, y: float, r: float, color: Color) -> None:
    shape = ((0.15, -1), (-0.6, 0.15), (-0.08, 0.15), (-0.2, 1), (0.6, -0.25), (0.06, -0.25))
    c.polygon([(x + px * r, y + py * r) for px, py in shape], color)


def draw_sucker(c: Canvas, x: float, y: float, r: float, color: Color) -> None:
    c.circle(x, y, r, color)
    c.circle(x, y, r * 0.55, mix(color, INK, 0.5))


def draw_urchin(c: Canvas, x: float, y: float, r: float, t: float, color: Color, alarm: float) -> None:
    for k in range(22):
        a = k / 22 * 2 * math.pi + t * 0.25
        tip = r * (1.75 + 0.12 * math.sin(t * 5 + k * 2) + 0.4 * alarm)
        side = 0.11
        c.polygon([
            (x + math.cos(a - side) * r * 0.9, y + math.sin(a - side) * r * 0.9),
            (x + math.cos(a) * tip, y + math.sin(a) * tip),
            (x + math.cos(a + side) * r * 0.9, y + math.sin(a + side) * r * 0.9),
        ], mix(color, WHITE, 0.25 + 0.5 * alarm))
    c.circle(x, y, r + 6, INK)
    c.circle(x, y, r, color)
    c.circle(x - r * 0.35, y - r * 0.4, r * 0.16, mix(color, WHITE, 0.5))
