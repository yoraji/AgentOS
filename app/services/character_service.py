import base64
import io
import math
from collections import deque
from pathlib import Path

import httpx
from PIL import Image, ImageFilter

from app.config import Settings, get_settings
from app.schemas import VisualBrief
from app.services.image_generator import CinematicImageService

SENSEI_SEED = 4127

SENSEI_PORTRAIT_PROMPT = (
    "Original anime mentor character portrait, upper body of a calm wise young sensei with short black hair "
    "and sharp dark eyes, wearing a dark charcoal high-collared cloak with subtle crimson inner lining, "
    "holding a closed ancient scroll at chest level, confident relaxed posture, modern cel-shaded anime style, "
    "clean crisp dark outlines, detailed hair and fabric folds, subtle crimson rim light, "
    "isolated on a completely flat uniform solid bright green chroma key background (#00FF00), "
    "no background shadows, no scenery, no text, no letters, no watermark, no border"
)


class CharacterService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.image_service = CinematicImageService(self.settings)

    async def ensure_character(self, force: bool = False, work_dir: Path | None = None) -> Path:
        out_path = self.settings.sensei_character_image
        if out_path.exists() and not force:
            return out_path

        out_path.parent.mkdir(parents=True, exist_ok=True)
        scratch = work_dir or out_path.parent / "_character_build"
        scratch.mkdir(parents=True, exist_ok=True)

        if self.settings.openai_api_key:
            try:
                raw = await self._generate_openai_transparent()
                out_path.write_bytes(raw)
                return out_path
            except Exception:
                pass

        brief = VisualBrief(
            prompt=SENSEI_PORTRAIT_PROMPT,
            negative_prompt=(
                "background scenery, dojo, room, gradient background, shadow on background, text, letters, "
                "watermark, logo, border, frame, extra fingers, deformed hands, blurry, photorealistic, 3d render"
            ),
            focal_point_y=0.42,
            lighting_style="clean cel-shaded anime lighting with subtle crimson rim light",
            color_palette=["#00FF00", "#1E293B", "#E11D2E"],
        )
        plate = await self.image_service.generate_base_plate(brief, scratch, seed=SENSEI_SEED)
        cutout = self._remove_solid_background(plate.image)
        cutout.save(out_path, format="PNG", optimize=True)
        return out_path

    async def _generate_openai_transparent(self) -> bytes:
        payload = {
            "model": self.settings.openai_image_model,
            "prompt": SENSEI_PORTRAIT_PROMPT.replace(
                "isolated on a completely flat uniform solid bright green chroma key background (#00FF00), "
                "no background shadows, no scenery, ",
                "isolated on a transparent background, ",
            ),
            "size": "1024x1536",
            "background": "transparent",
            "quality": "high",
            "n": 1,
        }
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        async with httpx.AsyncClient(timeout=self.settings.image_timeout_seconds) as client:
            response = await client.post(
                f"{self.settings.openai_base_url}/images/generations",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            item = response.json()["data"][0]
            if item.get("b64_json"):
                return base64.b64decode(item["b64_json"])
            download = await client.get(item["url"])
            download.raise_for_status()
            return download.content

    @staticmethod
    def _remove_solid_background(img: Image.Image, step_tolerance: float = 26.0) -> Image.Image:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if h > 100:
            rgb = rgb.crop((0, 0, w, int(h * 0.945)))
            w, h = rgb.size

        px = rgb.load()
        corners = [px[2, 2], px[w - 3, 2], px[2, h - 3], px[w - 3, h - 3]]
        bg = tuple(sorted(c[i] for c in corners)[len(corners) // 2] for i in range(3))
        bg_is_green = bg[1] > bg[0] + 50 and bg[1] > bg[2] + 50

        alpha = Image.new("L", (w, h), 255)
        apx = alpha.load()
        visited = bytearray(w * h)
        queue: deque[tuple[int, int]] = deque()

        def is_bg(x: int, y: int, from_x: int | None = None, from_y: int | None = None) -> bool:
            r, g, b = px[x, y]
            if bg_is_green:
                if g > r + 35 and g > b + 35 and g > 90:
                    return True
                return False
            neutral_light = (max(r, g, b) - min(r, g, b) <= 22) and min(r, g, b) >= 88
            if not neutral_light:
                return False
            if from_x is None:
                return math.sqrt((r - bg[0]) ** 2 + (g - bg[1]) ** 2 + (b - bg[2]) ** 2) <= 85
            pr, pg, pb = px[from_x, from_y]
            return math.sqrt((r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2) <= step_tolerance

        for x in range(w):
            for y in (0, h - 1):
                if is_bg(x, y) and not visited[y * w + x]:
                    visited[y * w + x] = 1
                    queue.append((x, y))
        for y in range(h):
            for x in (0, w - 1):
                if is_bg(x, y) and not visited[y * w + x]:
                    visited[y * w + x] = 1
                    queue.append((x, y))

        while queue:
            x, y = queue.popleft()
            apx[x, y] = 0
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < w and 0 <= ny < h and not visited[ny * w + nx] and is_bg(nx, ny, x, y):
                    visited[ny * w + nx] = 1
                    queue.append((nx, ny))

        alpha = alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(radius=0.8))
        rgba = rgb.convert("RGBA")
        rgba.putalpha(alpha)

        bbox = alpha.point(lambda v: 255 if v > 24 else 0).getbbox()
        if bbox:
            pad = 10
            x1 = max(0, bbox[0] - pad)
            y1 = max(0, bbox[1] - pad)
            x2 = min(w, bbox[2] + pad)
            y2 = min(h, bbox[3] + pad)
            rgba = rgba.crop((x1, y1, x2, y2))
        return rgba
