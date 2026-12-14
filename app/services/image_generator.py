import asyncio
import base64
import io
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx
from PIL import Image, ImageDraw, ImageFilter

from app.config import Settings, get_settings
from app.schemas import VisualBrief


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
            except Exception:
                if provider == "openai":
                    raise

        if provider in ("auto", "pollinations"):
            try:
                return await self._generate_pollinations(brief, work_dir, seed)
            except Exception:
                if provider == "pollinations":
                    raise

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
        waited_for_limit = False
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            succeeded = False
            for attempt in range(4):
                remaining = deadline - time.monotonic()
                if remaining <= 8.0:
                    break
                try:
                    response = await client.get(url, headers=headers)
                    if response.status_code in (402, 429, 500, 502, 503, 504):
                        if response.status_code in (402, 429) and waited_for_limit:
                            response.raise_for_status()
                        last_error = httpx.HTTPStatusError(
                            f"Transient image provider status {response.status_code}",
                            request=response.request,
                            response=response,
                        )
                        hinted = self._parse_retry_after(response)
                        wait_s = hinted + 1.0 if hinted > 0 else 5.0 * (attempt + 1)
                        if response.status_code in (402, 429):
                            waited_for_limit = True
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

    def _generate_procedural(self, brief: VisualBrief, work_dir: Path, seed: int) -> BasePlateResult:
        rng = random.Random(seed)
        w, h = 1440, 2560
        img = Image.new("RGB", (w, h))
        px = img.load()

        for y in range(h):
            ty = y / h
            for x in range(w):
                tx = (x - w / 2) / (w / 2)
                warm = max(0.0, 1.0 - math.hypot(tx * 0.9, (ty - 0.40) * 1.3)) ** 1.8
                horizon = math.exp(-((ty - 0.68) ** 2) / 0.006)
                px[x, y] = (
                    int(min(255, 6 + 12 * ty + 155 * warm + 40 * horizon)),
                    int(min(255, 12 + 18 * ty + 92 * warm + 55 * horizon)),
                    int(min(255, 22 + 24 * ty + 36 * warm + 70 * horizon)),
                )

        haze = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(haze)
        for _ in range(7):
            cx = rng.randint(-100, w + 100)
            cy = rng.randint(int(h * 0.45), int(h * 0.85))
            rw, rh = rng.randint(350, 800), rng.randint(80, 220)
            hdraw.ellipse((cx - rw, cy - rh, cx + rw, cy + rh), fill=(110, 160, 190, 22))
        haze = haze.filter(ImageFilter.GaussianBlur(radius=60))
        img = Image.alpha_composite(img.convert("RGBA"), haze)

        shafts = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shafts)
        for offset in (-260, -60, 160):
            sdraw.polygon(
                [(w / 2 + offset - 30, -50), (w / 2 + offset + 60, -50), (w / 2 + offset + 320, h * 0.75), (w / 2 + offset - 180, h * 0.75)],
                fill=(245, 180, 100, 16),
            )
        shafts = shafts.filter(ImageFilter.GaussianBlur(radius=35))
        img = Image.alpha_composite(img, shafts)

        ground = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(ground)
        gdraw.rectangle((0, int(h * 0.74), w, h), fill=(4, 7, 12, 235))
        for i in range(26):
            ry = int(h * 0.74) + i * 26
            spread = int(90 + i * 16)
            alpha = max(4, 90 - i * 3)
            gdraw.line([(w / 2 - spread, ry), (w / 2 + spread, ry)], fill=(235, 160, 80, alpha), width=8)
        ground = ground.filter(ImageFilter.GaussianBlur(radius=6))
        img = Image.alpha_composite(img, ground)

        architecture = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        adraw = ImageDraw.Draw(architecture)
        for px_x in (140, w - 140):
            adraw.rectangle((px_x - 36, int(h * 0.22), px_x + 36, int(h * 0.74)), fill=(8, 6, 10, 245))
            adraw.rectangle((px_x - 44, int(h * 0.22), px_x + 44, int(h * 0.74)), outline=(190, 50, 45, 90), width=3)
        adraw.rectangle((60, int(h * 0.22), w - 60, int(h * 0.22) + 44), fill=(8, 6, 10, 250))
        architecture = architecture.filter(ImageFilter.GaussianBlur(radius=1.5))
        img = Image.alpha_composite(img, architecture)

        scroll = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        scdraw = ImageDraw.Draw(scroll)
        sx1, sy1, sx2, sy2 = int(w * 0.28), int(h * 0.36), int(w * 0.72), int(h * 0.66)
        scdraw.rounded_rectangle((sx1, sy1, sx2, sy2), radius=18, fill=(245, 220, 175, 32), outline=(255, 205, 130, 210), width=4)
        scdraw.rectangle((sx1 - 26, sy1 - 14, sx1 + 6, sy2 + 14), fill=(22, 14, 12, 255), outline=(255, 190, 110, 220), width=3)
        scdraw.rectangle((sx2 - 6, sy1 - 14, sx2 + 26, sy2 + 14), fill=(22, 14, 12, 255), outline=(255, 190, 110, 220), width=3)
        for row in range(9):
            ly = sy1 + 60 + row * 52
            line_w = rng.randint(int((sx2 - sx1) * 0.42), int((sx2 - sx1) * 0.78))
            scdraw.rounded_rectangle((sx1 + 54, ly, sx1 + 54 + line_w, ly + 10), radius=5, fill=(255, 215, 145, rng.randint(90, 200)))
        glow_scroll = scroll.filter(ImageFilter.GaussianBlur(radius=18))
        img = Image.alpha_composite(img, glow_scroll)
        img = Image.alpha_composite(img, scroll)

        particles = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(particles)
        for _ in range(140):
            x = rng.gauss(w / 2, w * 0.22)
            y = rng.uniform(h * 0.15, h * 0.78)
            r = rng.uniform(1.2, 5.5)
            a = rng.randint(35, 165)
            pdraw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 205, 135, a))
        particles = particles.filter(ImageFilter.GaussianBlur(radius=1.4))
        img = Image.alpha_composite(img, particles)

        raw_path = work_dir / "raw_plate_procedural.png"
        rgb = img.convert("RGB")
        rgb.save(raw_path)
        return BasePlateResult(image=rgb, provider="procedural:cinematic_fallback", raw_path=raw_path)
