import json
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

from app.agent.critic import EMOJI_PATTERN
from app.config import Settings, get_settings
from app.schemas import LessonPackage, QualityCheck


class QualityVerifier:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def verify(self, image_path: Path, lesson: LessonPackage, manifest_path: Path) -> list[QualityCheck]:
        checks: list[QualityCheck] = []
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        safe_left, safe_top, safe_right, safe_bottom = manifest["safe_area"]

        with Image.open(image_path) as img:
            fmt = img.format
            mode = img.mode
            w, h = img.size
            rgb = img.convert("RGB")

        checks.append(
            QualityCheck(
                name="resolution_9_16",
                passed=(w, h) == (1080, 1920),
                detail=f"Image is {w}x{h} pixels (target 1080x1920, 9:16).",
            )
        )
        checks.append(
            QualityCheck(
                name="png_format",
                passed=fmt == "PNG" and mode in ("RGB", "RGBA"),
                detail=f"Format={fmt}, mode={mode}, size={image_path.stat().st_size / 1024:.0f} KB.",
            )
        )

        violations: list[str] = []
        for region in manifest["regions"]:
            x1, y1, x2, y2 = region["bbox"]
            if x1 < safe_left or x2 > safe_right or y1 < safe_top or y2 > safe_bottom:
                violations.append(f"{region['name']} {region['bbox']}")
        checks.append(
            QualityCheck(
                name="tiktok_safe_zones",
                passed=not violations,
                detail=(
                    f"All {len(manifest['regions'])} elements sit inside [{safe_left}, {safe_top}, {safe_right}, {safe_bottom}]."
                    if not violations
                    else f"Outside safe area: {', '.join(violations)}"
                ),
            )
        )

        _, clear_y1, _, clear_y2 = manifest["subject_clear_zone"]
        overlaps = [
            r["name"]
            for r in manifest["regions"]
            if r["name"] != "quote_panel" and r["bbox"][1] < clear_y2 and r["bbox"][3] > clear_y1
        ]
        checks.append(
            QualityCheck(
                name="centered_subject_unobstructed",
                passed=not overlaps,
                detail=(
                    f"Subject zone y={clear_y1}..{clear_y2} is clear of text."
                    if not overlaps
                    else f"Text overlaps subject zone: {', '.join(overlaps)}"
                ),
            )
        )

        weak = [
            f"{r['name']} ({r['contrast_ratio']:.2f}:1)"
            for r in manifest["regions"]
            if r["font_size"] > 0 and r["contrast_ratio"] < 4.5
        ]
        min_ratio = min(
            (r["contrast_ratio"] for r in manifest["regions"] if r["font_size"] > 0),
            default=0.0,
        )
        checks.append(
            QualityCheck(
                name="text_contrast",
                passed=not weak,
                detail=f"Minimum text contrast {min_ratio:.2f}:1 (WCAG AA requires 4.5:1)." + (f" Low: {weak}" if weak else ""),
            )
        )

        cx1, cy1 = int(w * 0.18), int(h * 0.34)
        cx2, cy2 = int(w * 0.82), int(h * 0.76)
        subject_crop = rgb.crop((cx1, cy1, cx2, cy2)).convert("L")
        hist = subject_crop.filter(ImageFilter.FIND_EDGES).histogram()
        total = sum(hist)
        cumulative = 0
        p97 = 0
        for value, count in enumerate(hist):
            cumulative += count
            if cumulative >= total * 0.97:
                p97 = value
                break
        checks.append(
            QualityCheck(
                name="subject_detail_sharpness",
                passed=p97 >= 18,
                detail=f"Central 97th-percentile edge detail: {p97} (threshold >= 18; rejects blurry/flat plates).",
            )
        )

        tag_bands = [
            (int(w * 0.68), int(h * 0.95), int(w * 0.98), int(h * 0.995)),
            (int(w * 0.02), int(h * 0.95), int(w * 0.32), int(h * 0.995)),
        ]
        band_edge_p90: list[int] = []
        for box in tag_bands:
            band_edges = rgb.crop(box).convert("L").filter(ImageFilter.FIND_EDGES)
            band_hist = band_edges.histogram()
            band_total = sum(band_hist)
            band_cum = 0
            for value, count in enumerate(band_hist):
                band_cum += count
                if band_cum >= band_total * 0.90:
                    band_edge_p90.append(value)
                    break
        checks.append(
            QualityCheck(
                name="watermark_free_corners",
                passed=all(p90 < 25 for p90 in band_edge_p90),
                detail=f"Bottom tag-band edge p90 {band_edge_p90} (bright watermark strokes rejected).",
            )
        )

        border_px = 6
        top_strip = rgb.crop((0, 0, w, border_px))
        bottom_strip = rgb.crop((0, h - border_px, w, h))
        left_strip = rgb.crop((0, 0, border_px, h))
        right_strip = rgb.crop((w - border_px, 0, w, h))
        strip_stds = [
            sum(ImageStat.Stat(s).stddev) / 3.0
            for s in (top_strip, bottom_strip, left_strip, right_strip)
        ]
        uniform_frame = all(std < 1.2 for std in strip_stds)
        checks.append(
            QualityCheck(
                name="no_artificial_borders",
                passed=not uniform_frame,
                detail=f"Edge variance stddev={[round(s, 2) for s in strip_stds]} (uniform frame rejected).",
            )
        )

        full_copy = lesson.model_dump_json()
        copy_ok = not EMOJI_PATTERN.search(full_copy) and "#" not in lesson.full_narration
        checks.append(
            QualityCheck(
                name="clean_copy_no_emojis",
                passed=copy_ok,
                detail="No emojis or inline hashtags in narration or poster copy." if copy_ok else "Emojis/hashtags found in copy.",
            )
        )
        return checks
