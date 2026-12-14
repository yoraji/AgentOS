import base64
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import ValidationError

from app.agent.creative.models import FrameInterpretation
from app.config import Settings, get_settings


@runtime_checkable
class VisionBackend(Protocol):
    name: str

    async def is_available(self) -> bool: ...

    async def describe_frames(self, frames: list[tuple[float, int | None, Path]], context: str) -> list[FrameInterpretation]: ...


@runtime_checkable
class TranscriptionBackend(Protocol):
    name: str

    async def is_available(self) -> bool: ...

    async def transcribe(self, audio_path: Path) -> dict[str, Any]: ...


class NullVisionBackend:
    name = "none"

    async def is_available(self) -> bool:
        return False

    async def describe_frames(self, frames: list[tuple[float, int | None, Path]], context: str) -> list[FrameInterpretation]:
        return []


class NullTranscriptionBackend:
    name = "none"

    async def is_available(self) -> bool:
        return False

    async def transcribe(self, audio_path: Path) -> dict[str, Any]:
        return {}


class OpenAIVisionBackend:
    def __init__(self, settings: Settings | None = None, model: str | None = None) -> None:
        self.settings = settings or get_settings()
        self.model = model or self.settings.creative_vision_model
        self.name = f"openai:{self.model}" if self.model else "openai:unconfigured"
        self._checked: bool | None = None

    async def is_available(self) -> bool:
        if self._checked is not None:
            return self._checked
        if not self.settings.openai_api_key or not self.model:
            self._checked = False
            return False
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    f"{self.settings.openai_base_url}/models/{self.model}",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                )
                self._checked = resp.status_code == 200
        except Exception:
            self._checked = False
        return self._checked

    async def describe_frames(self, frames: list[tuple[float, int | None, Path]], context: str) -> list[FrameInterpretation]:
        if not await self.is_available() or not frames:
            return []
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "You are inspecting rendered frames from a vertical TikTok video. "
                    f"Video context: {context}\n"
                    "For each frame, judge visual storytelling, scene relevance to the beat narration, "
                    "emotional atmosphere, and whether it adds information or merely decorates. "
                    'Return JSON only: {"frames": [{"timestamp": float, "scene_index": int, '
                    '"description": str, "scene_relevance_score": float, "emotional_tone": str}]}'
                ),
            }
        ]
        for ts, scene_idx, path in frames[:8]:
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "text", "text": f"timestamp={ts:.2f}s scene_index={scene_idx}"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{self.settings.openai_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.model,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "max_tokens": 1200,
                    "messages": [{"role": "user", "content": content}],
                },
            )
            resp.raise_for_status()
            raw = json.loads(resp.json()["choices"][0]["message"]["content"])

        submitted = sorted((float(ts), idx) for ts, idx, _ in frames[:8])
        gaps = [b[0] - a[0] for a, b in zip(submitted, submitted[1:]) if b[0] > a[0]]
        max_delta = max(0.5, min(gaps) * 0.75) if gaps else 1.0

        out: list[FrameInterpretation] = []
        for item in raw.get("frames", []):
            if not isinstance(item, dict):
                continue
            try:
                raw_ts = float(item.get("timestamp"))
            except (TypeError, ValueError):
                continue
            nearest_ts, nearest_scene = min(submitted, key=lambda s: abs(s[0] - raw_ts))
            if abs(nearest_ts - raw_ts) > max_delta:
                continue
            description = str(item.get("description") or "").strip()[:600]
            if not description:
                continue
            raw_score = item.get("scene_relevance_score")
            score = (
                round(max(0.0, min(10.0, float(raw_score))), 2)
                if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool)
                else None
            )
            tone = item.get("emotional_tone")
            try:
                out.append(
                    FrameInterpretation(
                        timestamp=nearest_ts,
                        scene_index=nearest_scene,
                        description=description,
                        scene_relevance_score=score,
                        emotional_tone=str(tone)[:80] if tone else None,
                        model_name=self.name,
                    )
                )
            except ValidationError:
                continue
        return out


class OpenAITranscriptionBackend:
    def __init__(self, settings: Settings | None = None, model: str | None = None) -> None:
        self.settings = settings or get_settings()
        self.model = model or self.settings.creative_asr_model
        self.name = f"openai:{self.model}" if self.model else "openai:unconfigured"
        self._checked: bool | None = None

    async def is_available(self) -> bool:
        if self._checked is not None:
            return self._checked
        if not self.settings.openai_api_key or not self.model:
            self._checked = False
            return False
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    f"{self.settings.openai_base_url}/models/{self.model}",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                )
                self._checked = resp.status_code == 200
        except Exception:
            self._checked = False
        return self._checked

    async def transcribe(self, audio_path: Path) -> dict[str, Any]:
        if not await self.is_available():
            return {}
        async with httpx.AsyncClient(timeout=60.0) as client:
            with audio_path.open("rb") as fh:
                resp = await client.post(
                    f"{self.settings.openai_base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    data={"model": self.model, "response_format": "verbose_json"},
                    files={"file": (audio_path.name, fh, "audio/wav")},
                )
            resp.raise_for_status()
            return resp.json()
