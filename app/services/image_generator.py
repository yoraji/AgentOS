import asyncio
import base64
import io
import logging
import math
import random
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx
from PIL import Image, ImageDraw, ImageFilter

from app.config import Settings, get_settings
from app.schemas import VisualBrief

logger = logging.getLogger(__name__)

@dataclass
class BasePlateResult:
    image: Image.Image
    provider: str
    raw_path: Path


class CinematicImageService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def generate_base_plate(
        self,
        brief: VisualBrief,
        work_dir: Path,
        seed: int | None = None,
    ) -> BasePlateResult:
        work_dir.mkdir(parents=True, exist_ok=True)
        provider = self.settings.image_provider.lower().strip()
        seed = seed if seed is not None else int(time.time()) % 1_000_000

        if provider in ("auto", "openai") and self.settings.openai_api_key:
            try:
                return await self._generate_openai(brief, work_dir)
            except Exception as exc:
                if provider == "openai":
                    raise
                logger.warning("OpenAI image failed, trying the next provider: %s", exc)

        if provider in ("auto", "pollinations"):
            try:
                return await self._generate_pollinations(brief, work_dir, seed)
            except Exception as exc:
                if provider == "pollinations":
                    raise
                logger.warning("Pollinations image failed, using the procedural drawing: %r", exc)

        return self._generate_procedural(brief, work_dir, seed)

    async def _generate_openai(self, brief: VisualBrief, work_dir: Path) -> BasePlateResult:
        model = self.settings.openai_image_model
        size = "1024x1536" if model.startswith("gpt-image") else "1024x1792"
        payload: dict[str, object] = {
            "model": model,
            "prompt": f"{brief.prompt}\nAvoid: {brief.negative_prompt}",
            "size": size,
            "n": 1,
        }
        if model.startswith("gpt-image"):
            payload["quality"] = "high"
        else:
            payload["quality"] = "hd"
            payload["response_format"] = "b64_json"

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
                raw_bytes = base64.b64decode(item["b64_json"])
            else:
                download = await client.get(item["url"])
                download.raise_for_status()
                raw_bytes = download.content

        raw_path = work_dir / "raw_plate_openai.png"
        raw_path.write_bytes(raw_bytes)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            plate = img.convert("RGB")
        return BasePlateResult(image=plate, provider=f"openai:{model}", raw_path=raw_path)

    async def _generate_pollinations(self, brief: VisualBrief, work_dir: Path, seed: int) -> BasePlateResult:
        encoded_prompt = quote(brief.prompt, safe="")
        negative = quote(brief.negative_prompt, safe="")
        enhance = str(self.settings.pollinations_enhance).lower()
        url = (
            f"{self.settings.pollinations_base_url}/{encoded_prompt}"
            f"?width={self.settings.video_width}&height={self.settings.video_height}"
            f"&model={self.settings.pollinations_model}&nologo=true&enhance={enhance}&seed={seed}&negative={negative}"
        )
        headers = {"User-Agent": "Mozilla/5.0 (compatible; AgentOs-CinematicRenderer/1.0)"}
        timeout = httpx.Timeout(
            connect=10.0,
            read=self.settings.image_timeout_seconds,
            write=10.0,
            pool=10.0,
        )
        deadline = time.monotonic() + self.settings.image_total_budget_seconds
        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            succeeded = False
            for attempt in range(6):
                remaining = deadline - time.monotonic()
                if remaining <= 8.0:
                    break
                try:
                    response = await client.get(url, headers=headers)
                    if response.status_code == 402:  # payment required: waiting will not help
                        response.raise_for_status()
                    if response.status_code in (429, 500, 502, 503, 504):
                        # Anonymous Pollinations allows one request per IP at a time: a 429 clears once the
                        # previous request finishes, so keep waiting while the time budget allows.
                        last_error = httpx.HTTPStatusError(
                            f"Transient image provider status {response.status_code}",
                            request=response.request,
                            response=response,
                        )
                        hinted = self._parse_retry_after(response)
                        wait_s = hinted + 1.0 if hinted > 0 else 5.0 * (attempt + 1)
                        if time.monotonic() + wait_s + 12.0 < deadline:
                            await asyncio.sleep(wait_s)
                            continue
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "")
                    if not content_type.startswith("image/"):
                        raise ValueError(f"Unexpected response content-type: {content_type}")
                    raw_bytes = response.content
                    succeeded = True
                    break
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_error = exc
                    if time.monotonic() + 8.0 < deadline:
                        await asyncio.sleep(4.0)
            if not succeeded:
                raise last_error or RuntimeError("Image generation failed within time budget")

        with Image.open(io.BytesIO(raw_bytes)) as img:
            plate = img.convert("RGB")
            if plate.width < 512 or plate.height < 512:
                raise ValueError(f"Generated plate too small: {plate.size}")

        raw_path = work_dir / "raw_plate_pollinations.jpg"
        raw_path.write_bytes(raw_bytes)
        return BasePlateResult(image=plate, provider=f"pollinations:{self.settings.pollinations_model}", raw_path=raw_path)

    @staticmethod
    def _parse_retry_after(response: httpx.Response) -> float:
        header = response.headers.get("retry-after")
        if header:
            try:
                return float(header)
            except ValueError:
                pass
        body = response.text[:500]
        match = re.search(r"every\s+(\d+)\s+seconds", body, re.I)
        if match:
            return float(match.group(1))
        match = re.search(r"retry after (\d+)\s*s", body, re.I)
        if match:
            return float(match.group(1))
        return 0.0

    # Offline fallback scenes. The motif follows the prompt and the palette is picked per prompt, so two
    # scenes of one video never get the same backdrop.
    _PALETTES = (
        # glow, horizon, line
        ((155, 92, 36), (40, 55, 70), (235, 160, 80)),     # amber
        ((112, 58, 170), (30, 40, 95), (196, 150, 255)),   # violet
        ((28, 122, 132), (18, 62, 74), (96, 232, 222)),    # teal
        ((165, 38, 52), (62, 28, 42), (255, 112, 112)),    # crimson
        ((172, 132, 48), (72, 60, 40), (255, 214, 120)),   # dawn gold
        ((40, 90, 170), (22, 36, 80), (120, 180, 255)),    # night blue
    )
    _MOTIFS = (
        ("orb", ("question", "orb", "dojo", "mystery", "curious")),
        ("scroll", ("scroll", "evidence", "library", "study", "research")),
        ("maze", ("maze", "map", "path", "tools", "route", "labyrinth")),
        ("portal", ("shift", "door", "portal", "sudden", "gate", "twist")),
        ("stairs", ("stairs", "chart", "seal", "rise", "growth", "climb", "edge")),
        ("constellation", ("page", "viewer", "star", "network", "connect", "constellation")),
    )

    @classmethod
    def _procedural_style(cls, prompt: str) -> tuple[str, tuple[tuple[int, int, int], ...]]:
        key = zlib.crc32(prompt.encode("utf-8"))
        low = prompt.lower()
        index = next((i for i, (_, words) in enumerate(cls._MOTIFS) if any(w in low for w in words)), key % len(cls._MOTIFS))
        return cls._MOTIFS[index][0], cls._PALETTES[index % len(cls._PALETTES)]  # one colour per motif

    def _generate_procedural(self, brief: VisualBrief, work_dir: Path, seed: int) -> BasePlateResult:
        motif, (glow, horizon_c, line) = self._procedural_style(brief.prompt)
        rng = random.Random(seed ^ zlib.crc32(brief.prompt.encode("utf-8")))
        w, h = 1440, 2560
        # Paint the sky small and upscale it: smooth, and ~40x faster than per-pixel at full size.
        sw, sh = 180, 320
        sky = Image.new("RGB", (sw, sh))
        px = sky.load()
        cy = rng.uniform(0.32, 0.48)
        for y in range(sh):
            ty = y / sh
            for x in range(sw):
                tx = (x - sw / 2) / (sw / 2)
                warm = max(0.0, 1.0 - math.hypot(tx * 0.9, (ty - cy) * 1.3)) ** 1.8
                band = math.exp(-((ty - 0.68) ** 2) / 0.006)
                px[x, y] = tuple(int(min(255, base + 14 * ty + g * warm + hz * band))
                                 for base, g, hz in zip((6, 12, 22), glow, horizon_c))
        img = sky.resize((w, h), Image.BICUBIC).convert("RGBA")

        haze = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(haze)
        for _ in range(7):
            hx = rng.randint(-100, w + 100)
            hy = rng.randint(int(h * 0.45), int(h * 0.85))
            rw, rh = rng.randint(350, 800), rng.randint(80, 220)
            hdraw.ellipse((hx - rw, hy - rh, hx + rw, hy + rh), fill=(*horizon_c, 40))
        img = Image.alpha_composite(img, haze.filter(ImageFilter.GaussianBlur(radius=60)))

        ground = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(ground)
        gdraw.rectangle((0, int(h * 0.74), w, h), fill=(4, 7, 12, 235))
        for i in range(26):
            ry = int(h * 0.74) + i * 26
            spread = int(90 + i * 16)
            gdraw.line([(w / 2 - spread, ry), (w / 2 + spread, ry)], fill=(*line, max(4, 90 - i * 3)), width=8)
        img = Image.alpha_composite(img, ground.filter(ImageFilter.GaussianBlur(radius=6)))

        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        getattr(self, f"_motif_{motif}")(ImageDraw.Draw(layer), w, h, rng, line)
        img = Image.alpha_composite(img, layer.filter(ImageFilter.GaussianBlur(radius=18)))
        img = Image.alpha_composite(img, layer)

        particles = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(particles)
        for _ in range(140):
            x = rng.gauss(w / 2, w * 0.22)
            y = rng.uniform(h * 0.15, h * 0.78)
            r = rng.uniform(1.2, 5.5)
            pdraw.ellipse((x - r, y - r, x + r, y + r), fill=(*line, rng.randint(35, 165)))
        img = Image.alpha_composite(img, particles.filter(ImageFilter.GaussianBlur(radius=1.4)))

        raw_path = work_dir / "raw_plate_procedural.png"
        rgb = img.convert("RGB")
        rgb.save(raw_path)
        return BasePlateResult(image=rgb, provider=f"procedural:{motif}", raw_path=raw_path)


    # ---- motifs: each draws one glowing centrepiece onto an RGBA layer --------------------------------

    @staticmethod
    def _motif_scroll(d: ImageDraw.ImageDraw, w: int, h: int, rng: random.Random, c: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = int(w * 0.28), int(h * 0.36), int(w * 0.72), int(h * 0.66)
        d.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=(*c, 32), outline=(*c, 210), width=4)
        d.rectangle((x1 - 26, y1 - 14, x1 + 6, y2 + 14), fill=(22, 14, 12, 255), outline=(*c, 220), width=3)
        d.rectangle((x2 - 6, y1 - 14, x2 + 26, y2 + 14), fill=(22, 14, 12, 255), outline=(*c, 220), width=3)
        for row in range(9):
            ly = y1 + 60 + row * 52
            lw = rng.randint(int((x2 - x1) * 0.42), int((x2 - x1) * 0.78))
            d.rounded_rectangle((x1 + 54, ly, x1 + 54 + lw, ly + 10), radius=5, fill=(*c, rng.randint(90, 200)))

    @staticmethod
    def _motif_orb(d: ImageDraw.ImageDraw, w: int, h: int, rng: random.Random, c: tuple[int, int, int]) -> None:
        cx, cy = w / 2, h * 0.46
        for i, r in enumerate((150, 250, 360, 480)):
            d.ellipse((cx - r, cy - r * 0.35, cx + r, cy + r * 0.35), outline=(*c, 170 - i * 30), width=5)
        d.ellipse((cx - 120, cy - 120, cx + 120, cy + 120), fill=(*c, 200))
        d.ellipse((cx - 70, cy - 70, cx + 70, cy + 70), fill=(255, 250, 235, 230))

    @staticmethod
    def _motif_maze(d: ImageDraw.ImageDraw, w: int, h: int, rng: random.Random, c: tuple[int, int, int]) -> None:
        cell, x0, y0, cols, rows = 110, int(w * 0.16), int(h * 0.30), 10, 10
        for gy in range(rows + 1):
            for gx in range(cols + 1):
                x, y = x0 + gx * cell, y0 + gy * cell
                if gx < cols and rng.random() < 0.55:
                    d.line([(x, y), (x + cell, y)], fill=(*c, 190), width=7)
                if gy < rows and rng.random() < 0.55:
                    d.line([(x, y), (x, y + cell)], fill=(*c, 190), width=7)
        d.ellipse((x0 + 4.5 * cell - 30, y0 + 9.5 * cell - 30, x0 + 4.5 * cell + 30, y0 + 9.5 * cell + 30), fill=(255, 250, 235, 230))

    @staticmethod
    def _motif_portal(d: ImageDraw.ImageDraw, w: int, h: int, rng: random.Random, c: tuple[int, int, int]) -> None:
        cx, top, bottom, half = w / 2, h * 0.30, h * 0.74, w * 0.20
        for i in range(5):
            pad = i * 26
            d.rounded_rectangle((cx - half - pad, top - pad, cx + half + pad, bottom), radius=int(half + pad),
                                outline=(*c, 200 - i * 35), width=6)
        d.rounded_rectangle((cx - half + 20, top + 20, cx + half - 20, bottom), radius=int(half - 20), fill=(*c, 150))
        d.rounded_rectangle((cx - half * 0.45, top + 200, cx + half * 0.45, bottom), radius=int(half * 0.45), fill=(255, 248, 230, 200))

    @staticmethod
    def _motif_stairs(d: ImageDraw.ImageDraw, w: int, h: int, rng: random.Random, c: tuple[int, int, int]) -> None:
        steps, x0, y0, sw_, sh_ = 8, int(w * 0.14), int(h * 0.72), int(w * 0.09), int(h * 0.045)
        for i in range(steps):
            x, y = x0 + i * sw_, y0 - i * sh_
            d.rectangle((x, y - sh_, x + sw_ + 2, y0), fill=(10, 10, 16, 235), outline=(*c, 200), width=4)
        tx, ty = x0 + steps * sw_, y0 - steps * sh_ - 40
        d.ellipse((tx - 70, ty - 70, tx + 70, ty + 70), fill=(255, 250, 235, 230))
        d.ellipse((tx - 150, ty - 150, tx + 150, ty + 150), outline=(*c, 160), width=6)

    @staticmethod
    def _motif_constellation(d: ImageDraw.ImageDraw, w: int, h: int, rng: random.Random, c: tuple[int, int, int]) -> None:
        points = [(rng.uniform(w * 0.15, w * 0.85), rng.uniform(h * 0.22, h * 0.68)) for _ in range(14)]
        for i, (x, y) in enumerate(points):
            nearest = sorted(points, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)[1:3]
            for nx, ny in nearest:
                d.line([(x, y), (nx, ny)], fill=(*c, 150), width=4)
        for i, (x, y) in enumerate(points):
            r = 26 if i % 4 == 0 else 14
            d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 250, 235, 230) if i % 4 == 0 else (*c, 230))
