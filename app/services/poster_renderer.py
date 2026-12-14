import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

from app.config import Settings, get_settings
from app.schemas import LessonPackage, VisualBrief

CRIMSON = (235, 45, 62)
CRIMSON_BRIGHT = (255, 92, 108)
GOLD = (245, 195, 115)
WHITE = (250, 251, 253)
MUTED = (168, 178, 194)
INK = (4, 6, 11)


@dataclass
class RenderedTextRegion:
    name: str
    text: str
    bbox: tuple[int, int, int, int]
    font_size: int
    contrast_ratio: float


class PosterRenderer:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.width = self.settings.video_width
        self.height = self.settings.video_height

    def render_poster(
        self,
        base_image: Image.Image,
        lesson: LessonPackage,
        brief: VisualBrief,
        out_path: Path,
        work_dir: Path,
    ) -> list[RenderedTextRegion]:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        upscaled = base_image.width < self.width or base_image.height < self.height
        canvas = self._cover_resize(base_image, brief.focal_point_y)
        canvas = self._cinematic_grade(canvas, upscaled=upscaled)
        canvas = self._apply_scrims(canvas, top_peak=185, bottom_start=1020)

        cx = (self.settings.tiktok_safe_left + self.settings.tiktok_safe_right) // 2
        max_w = self.settings.tiktok_safe_right - self.settings.tiktok_safe_left - 16
        regions: list[RenderedTextRegion] = []
        draw = ImageDraw.Draw(canvas, "RGBA")

        draw.rounded_rectangle((cx - 24, 290, cx + 24, 295), radius=2, fill=(*CRIMSON_BRIGHT, 255))

        short_concept = lesson.concept.split(" (")[0].upper()
        kicker_font = self._load_font(25, weight="bold")
        kicker_text = f"LESSON {lesson.lesson_number:02d}   /   {short_concept}"
        kw = self._tracked_width(kicker_font, kicker_text, tracking=4)
        kx = cx - kw // 2
        ky = 314
        self._draw_tracked(draw, (kx, ky), kicker_text, kicker_font, (*GOLD, 255), tracking=4)
        regions.append(
            self._make_region(canvas, "kicker", kicker_text, (kx - 10, ky - 6, kx + kw + 10, ky + 38), 25)
        )

        hook_font, hook_lines, hook_lh = self._fit_text(
            lesson.poster_hook,
            max_width=max_w,
            max_lines=3,
            start_size=72,
            min_size=50,
            weight="black",
            line_spacing=1.12,
        )
        hook_y = 372
        for i, line in enumerate(hook_lines):
            lw = draw.textlength(line, font=hook_font)
            tx = cx - lw / 2
            ty = hook_y + i * hook_lh
            draw.text((tx + 2, ty + 4), line, font=hook_font, fill=(0, 0, 0, 210))
            color = CRIMSON_BRIGHT if i == len(hook_lines) - 1 and len(hook_lines) > 1 else WHITE
            draw.text((tx, ty), line, font=hook_font, fill=(*color, 255))
            regions.append(
                self._make_region(
                    canvas,
                    f"hook_line_{i}",
                    line,
                    (int(tx) - 8, int(ty) - 4, int(tx + lw) + 8, int(ty + hook_lh)),
                    hook_font.size,
                )
            )

        hook_bottom = hook_y + len(hook_lines) * hook_lh
        caption_top = 1252

        takeaway_font, takeaway_lines, takeaway_lh = self._fit_text(
            lesson.poster_takeaway,
            max_width=max_w - 32,
            max_lines=3,
            start_size=48,
            min_size=38,
            weight="bold",
            line_spacing=1.24,
        )
        takeaway_h = len(takeaway_lines) * takeaway_lh
        takeaway_bottom = self.settings.tiktok_safe_bottom - 36
        takeaway_y = takeaway_bottom - takeaway_h

        draw.rounded_rectangle((cx - 30, takeaway_y - 44, cx + 30, takeaway_y - 39), radius=2, fill=(*CRIMSON_BRIGHT, 255))
        micro_font = self._load_font(22, weight="bold")
        micro = "KEY TAKEAWAY"
        mw = self._tracked_width(micro_font, micro, tracking=4)
        self._draw_tracked(draw, (cx - mw // 2, takeaway_y - 84), micro, micro_font, (*MUTED, 255), tracking=4)

        for i, line in enumerate(takeaway_lines):
            lw = draw.textlength(line, font=takeaway_font)
            tx = cx - lw / 2
            ty = takeaway_y + i * takeaway_lh
            draw.text((tx + 1, ty + 3), line, font=takeaway_font, fill=(0, 0, 0, 190))
            draw.text((tx, ty), line, font=takeaway_font, fill=(*WHITE, 255))
            regions.append(
                self._make_region(
                    canvas,
                    f"takeaway_line_{i}",
                    line,
                    (int(tx) - 8, int(ty) - 4, int(tx + lw) + 8, int(ty + takeaway_lh)),
                    takeaway_font.size,
                )
            )

        final_rgb = canvas.convert("RGB")
        final_rgb.save(out_path, format="PNG", optimize=True)
        manifest = {
            "image": str(out_path),
            "width": self.width,
            "height": self.height,
            "safe_area": [
                self.settings.tiktok_safe_left,
                self.settings.tiktok_safe_top,
                self.settings.tiktok_safe_right,
                self.settings.tiktok_safe_bottom,
            ],
            "subject_clear_zone": [0, int(hook_bottom + 16), self.width, caption_top - 16],
            "regions": [
                {
                    "name": r.name,
                    "text": r.text,
                    "bbox": list(r.bbox),
                    "font_size": r.font_size,
                    "contrast_ratio": round(r.contrast_ratio, 2),
                }
                for r in regions
            ],
        }
        (work_dir / "layout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return regions

    def render_video_overlay(
        self,
        caption: str,
        tag: str | None,
        concept: str,
        scene_index: int,
        total_scenes: int,
        progress: float,
        is_hook: bool,
        out_path: Path,
    ) -> None:
        overlay = self._scrim_layer(self.width, self.height, top_peak=150, bottom_start=1060)
        draw = ImageDraw.Draw(overlay, "RGBA")

        left = self.settings.tiktok_safe_left
        right = self.settings.tiktok_safe_right

        draw.rounded_rectangle((left, 286, left + 6, 338), radius=3, fill=(*CRIMSON_BRIGHT, 255))
        meta_font = self._load_font(25, weight="bold")
        short_concept = concept.split(" (")[0].upper()
        self._draw_tracked(draw, (left + 24, 296), f"SENSEI AI  ·  {short_concept}"[:36], meta_font, (*WHITE, 245), tracking=3)

        counter = f"{scene_index + 1:02d} / {total_scenes:02d}"
        cw = draw.textlength(counter, font=meta_font)
        draw.text((right - cw, 296), counter, font=meta_font, fill=(*MUTED, 240))

        if tag and not is_hook:
            tag_font = self._load_font(22, weight="bold")
            self._draw_tracked(draw, (left, 1276), tag.upper()[:40], tag_font, (*GOLD, 255), tracking=3)
            line_y = 1318
        else:
            line_y = 1296

        cap_font, cap_lines, cap_lh = self._fit_text(
            caption,
            max_width=right - left - 24,
            max_lines=3,
            start_size=52,
            min_size=40,
            weight="black",
            line_spacing=1.18,
        )
        draw.rounded_rectangle((left, line_y, left + 56, line_y + 5), radius=2, fill=(*CRIMSON_BRIGHT, 255))
        ty = line_y + 24
        for line in cap_lines:
            draw.text((left + 1, ty + 3), line, font=cap_font, fill=(0, 0, 0, 200))
            draw.text((left, ty), line, font=cap_font, fill=(*WHITE, 255))
            ty += cap_lh

        bar_x1, bar_x2, bar_y = left, right, 1518
        draw.rounded_rectangle((bar_x1, bar_y, bar_x2, bar_y + 5), radius=2, fill=(255, 255, 255, 50))
        active_x = bar_x1 + int((bar_x2 - bar_x1) * max(0.03, min(1.0, progress)))
        draw.rounded_rectangle((bar_x1, bar_y, active_x, bar_y + 5), radius=2, fill=(*CRIMSON_BRIGHT, 255))

        overlay.save(out_path, format="PNG")

    def _cover_resize(self, img: Image.Image, focal_y: float) -> Image.Image:
        rgb = img.convert("RGB")
        if focal_y <= 0.52:
            bottom_trim = int(rgb.height * 0.055)
            if bottom_trim > 0:
                rgb = rgb.crop((0, 0, rgb.width, rgb.height - bottom_trim))
        target_ratio = self.width / self.height
        src_ratio = rgb.width / rgb.height
        if src_ratio > target_ratio:
            crop_w = int(rgb.height * target_ratio)
            left = max(0, (rgb.width - crop_w) // 2)
            box = (left, 0, left + crop_w, rgb.height)
        else:
            crop_h = int(rgb.width / target_ratio)
            ideal_top = int(focal_y * rgb.height - crop_h * 0.48)
            top = max(0, min(rgb.height - crop_h, ideal_top))
            box = (0, top, rgb.width, top + crop_h)
        cropped = rgb.crop(box)
        return cropped.resize((self.width, self.height), Image.Resampling.LANCZOS)

    def _cinematic_grade(self, img: Image.Image, upscaled: bool = False) -> Image.Image:
        graded = ImageEnhance.Contrast(img).enhance(1.05)
        graded = ImageEnhance.Color(graded).enhance(1.04)
        if upscaled:
            graded = graded.filter(ImageFilter.UnsharpMask(radius=2.0, percent=125, threshold=2))
        else:
            graded = graded.filter(ImageFilter.UnsharpMask(radius=1.4, percent=105, threshold=3))

        w, h = graded.size
        vig_small = Image.new("L", (270, 480), 0)
        vpx = vig_small.load()
        for y in range(480):
            for x in range(270):
                dx = (x - 135) / 165
                dy = (y - 230) / 285
                dist = math.sqrt(dx * dx + dy * dy)
                vpx[x, y] = int(min(255, max(0.0, (dist - 0.58) / 0.80) ** 1.6 * 62))
        vig = vig_small.resize((w, h), Image.Resampling.BICUBIC)
        graded = Image.composite(Image.new("RGB", (w, h), (3, 4, 9)), graded, vig)

        rng = random.Random(42)
        grain_small = Image.new("L", (540, 960))
        grain_small.putdata([rng.randint(121, 135) for _ in range(540 * 960)])
        grain = grain_small.resize((w, h), Image.Resampling.NEAREST)
        graded = Image.blend(graded, Image.merge("RGB", (grain, grain, grain)), 0.025)
        return graded

    def _apply_scrims(self, img: Image.Image, top_peak: int, bottom_start: int) -> Image.Image:
        w, h = img.size
        overlay = self._scrim_layer(w, h, top_peak, bottom_start)
        return Image.alpha_composite(img.convert("RGBA"), overlay)

    @staticmethod
    def _scrim_layer(w: int, h: int, top_peak: int, bottom_start: int) -> Image.Image:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        px = overlay.load()
        for y in range(h):
            top_alpha = 0.0
            if 160 <= y <= 740:
                t = (y - 160) / (740 - 160)
                top_alpha = top_peak * math.sin(math.pi * min(1.0, t)) ** 0.9
            elif y < 160:
                top_alpha = 80 * (1.0 - y / 160)

            bot_alpha = 0.0
            if bottom_start <= y <= 1580:
                t = (y - bottom_start) / (1580 - bottom_start)
                bot_alpha = 215 * (t**1.15)
            elif y > 1580:
                bot_alpha = 215 + 33 * min(1.0, (y - 1580) / 300)

            alpha = int(min(248, max(top_alpha, bot_alpha)))
            if alpha <= 0:
                continue
            for x in range(w):
                px[x, y] = (*INK, alpha)
        return overlay

    def _load_font(self, size: int, weight: str = "bold") -> ImageFont.FreeTypeFont:
        mapping = {
            "black": [self.settings.font_black_path, self.settings.font_bold_path],
            "bold": [self.settings.font_bold_path, self.settings.font_black_path],
            "regular": [self.settings.font_regular_path, self.settings.font_bold_path],
        }
        candidates = mapping.get(weight, mapping["bold"]) + [
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        ]
        for path in candidates:
            if path.exists():
                return ImageFont.truetype(str(path), size=size)
        return ImageFont.load_default(size=size)

    def _fit_text(
        self,
        text: str,
        max_width: int,
        max_lines: int,
        start_size: int,
        min_size: int,
        weight: str,
        line_spacing: float,
    ) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
        for size in range(start_size, min_size - 1, -2):
            font = self._load_font(size, weight=weight)
            lines = self._wrap_text(text, font, max_width)
            if len(lines) <= max_lines:
                return font, lines, int(size * line_spacing)
        font = self._load_font(min_size, weight=weight)
        lines = self._wrap_text(text, font, max_width)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last = lines[-1]
            while last and font.getlength(last + "…") > max_width:
                last = last[:-1]
            lines[-1] = last.rstrip() + "…"
        return font, lines, int(min_size * line_spacing)

    @staticmethod
    def _wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if font.getlength(candidate) <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

    @staticmethod
    def _tracked_width(font: ImageFont.FreeTypeFont, text: str, tracking: int) -> int:
        if not text:
            return 0
        return int(sum(font.getlength(ch) for ch in text) + tracking * (len(text) - 1))

    def _draw_tracked(
        self,
        draw: ImageDraw.ImageDraw,
        xy: tuple[int, int],
        text: str,
        font: ImageFont.FreeTypeFont,
        fill: tuple[int, int, int, int],
        tracking: int,
    ) -> None:
        x, y = xy
        for ch in text:
            draw.text((x, y), ch, font=font, fill=fill)
            x += font.getlength(ch) + tracking

    def _make_region(
        self,
        canvas: Image.Image,
        name: str,
        text: str,
        bbox: tuple[int, int, int, int],
        font_size: int,
    ) -> RenderedTextRegion:
        x1, y1, x2, y2 = bbox
        pad = 24
        sx1, sy1 = max(0, x1 - pad), max(0, y1 - pad)
        sx2, sy2 = min(self.width, x2 + pad), min(self.height, y2 + pad)
        patch = canvas.crop((sx1, sy1, sx2, sy2)).convert("RGB")
        stat = ImageStat.Stat(patch)
        r, g, b = [v / 255.0 for v in stat.mean[:3]]
        bg_lum = self._relative_luminance(r, g, b)
        text_lum = self._relative_luminance(*(c / 255.0 for c in WHITE))
        ratio = (max(bg_lum, text_lum) + 0.05) / (min(bg_lum, text_lum) + 0.05)
        return RenderedTextRegion(name=name, text=text, bbox=bbox, font_size=font_size, contrast_ratio=ratio)

    @staticmethod
    def _relative_luminance(r: float, g: float, b: float) -> float:
        def channel(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
