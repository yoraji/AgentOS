import asyncio
import logging
import math
import shutil
import subprocess
import wave
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import imageio_ffmpeg

from app.config import Settings, get_settings
from app.schemas import Storyboard
from app.services import speech

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
SCENE_PAUSE_SECONDS = 0.45
# Max concurrent remote TTS requests (bounded to stay under provider rate limits).
TTS_CONCURRENCY = 4


@dataclass
class TTSResult:
    audio_path: Path
    provider: str
    scene_durations: list[float]
    scene_audio_paths: list[Path] = field(default_factory=list)
    reused_scenes: list[int] = field(default_factory=list)


class TTSService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()

    async def synthesize_storyboard(
        self,
        storyboard: Storyboard,
        work_dir: Path,
        reuse: dict[int, Path] | None = None,
    ) -> TTSResult:
        work_dir.mkdir(parents=True, exist_ok=True)
        remote = []
        if self.settings.elevenlabs_api_key and self.settings.elevenlabs_voice_id:
            remote.append(("ElevenLabs", self._synthesize_elevenlabs))
        if self.settings.openai_api_key:
            remote.append(("OpenAI", self._synthesize_openai))
        for name, synthesize in remote:
            try:
                return await synthesize(storyboard, work_dir, reuse)
            except httpx.HTTPError as exc:
                # e.g. 429 insufficient_quota: an account with no credits must not stop the whole run.
                logger.warning("%s voice failed, trying the next voice: %s", name, exc)
        if self.settings.windows_tts_voice and await asyncio.to_thread(speech.available):
            try:
                return await asyncio.to_thread(self._synthesize_windows, storyboard, work_dir, reuse)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                logger.warning("Windows voice failed, so the video will have no narration: %s", exc)
        # CPU-bound synthesis runs off the event loop so it overlaps with image generation.
        return await asyncio.to_thread(self._synthesize_offline, storyboard, work_dir, reuse)

    def _synthesize_windows(self, storyboard: Storyboard, work_dir: Path, reuse: dict[int, Path] | None) -> TTSResult:
        scene_wavs = [work_dir / f"scene_{idx}.wav" for idx in range(len(storyboard.scenes))]
        reused = [idx for idx, dst in enumerate(scene_wavs) if self._try_reuse(reuse, idx, dst)]
        pending = [idx for idx in range(len(scene_wavs)) if idx not in reused]
        if pending:
            raw = [work_dir / f"scene_{idx}_raw.wav" for idx in pending]
            speech.synthesize(
                [storyboard.scenes[idx].narration for idx in pending], raw, voice=self.settings.windows_tts_voice
            )
            for idx, path in zip(pending, raw, strict=True):
                self._normalize_to_wav(path, scene_wavs[idx])
        return self._assemble_scenes(scene_wavs, work_dir / "voiceover.wav", "windows_sapi", reused)

    async def _synthesize_elevenlabs(
        self,
        storyboard: Storyboard,
        work_dir: Path,
        reuse: dict[int, Path] | None = None,
    ) -> TTSResult:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.settings.elevenlabs_voice_id}"
        headers = {"xi-api-key": self.settings.elevenlabs_api_key or "", "Accept": "audio/mpeg"}

        def payload(text: str) -> dict:
            return {
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {"stability": 0.75, "similarity_boost": 0.85, "speed": 0.95},
            }

        return await self._synthesize_remote(storyboard, work_dir, reuse, url, headers, payload, "mp3", "elevenlabs")

    async def _synthesize_openai(
        self,
        storyboard: Storyboard,
        work_dir: Path,
        reuse: dict[int, Path] | None = None,
    ) -> TTSResult:
        url = f"{self.settings.openai_base_url}/audio/speech"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}

        def payload(text: str) -> dict:
            return {
                "model": "tts-1",
                "voice": self.settings.openai_tts_voice,
                "input": text,
                "response_format": "wav",
                "speed": 0.95,
            }

        return await self._synthesize_remote(storyboard, work_dir, reuse, url, headers, payload, "wav", "openai")

    async def _synthesize_remote(
        self,
        storyboard: Storyboard,
        work_dir: Path,
        reuse: dict[int, Path] | None,
        url: str,
        headers: dict[str, str],
        payload: Callable[[str], dict],
        raw_ext: str,
        provider: str,
    ) -> TTSResult:
        """Synthesize all scenes concurrently (bounded) while preserving scene order."""
        semaphore = asyncio.Semaphore(TTS_CONCURRENCY)
        reused: list[int] = []

        async with httpx.AsyncClient(timeout=90.0) as client:

            async def one(idx: int, text: str) -> Path:
                dst = work_dir / f"scene_{idx}.wav"
                if self._try_reuse(reuse, idx, dst):
                    reused.append(idx)
                    return dst
                async with semaphore:
                    response = await client.post(url, json=payload(text), headers=headers)
                    response.raise_for_status()
                raw_path = work_dir / f"scene_{idx}_raw.{raw_ext}"
                raw_path.write_bytes(response.content)
                return await asyncio.to_thread(self._normalize_to_wav, raw_path, dst)

            scene_wavs = list(
                await asyncio.gather(*(one(idx, scene.narration) for idx, scene in enumerate(storyboard.scenes)))
            )
        return self._assemble_scenes(scene_wavs, work_dir / "voiceover.wav", provider, sorted(reused))

    @staticmethod
    def _try_reuse(reuse: dict[int, Path] | None, idx: int, dst: Path) -> bool:
        cached = reuse.get(idx) if reuse else None
        if cached and cached.exists():
            if cached.resolve() != dst.resolve():
                shutil.copy2(cached, dst)
            return True
        return False

    def _normalize_to_wav(self, src: Path, dst: Path) -> Path:
        subprocess.run(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src),
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", str(SAMPLE_RATE), "-ac", "1", "-acodec", "pcm_s16le", str(dst),
            ],
            check=True,
        )
        return dst

    def _assemble_scenes(
        self,
        scene_wavs: list[Path],
        out_path: Path,
        provider: str,
        reused: list[int] | None = None,
    ) -> TTSResult:
        pause_frames = int(SAMPLE_RATE * SCENE_PAUSE_SECONDS)
        silence = array("h", [0] * pause_frames).tobytes()
        scene_durations: list[float] = []

        with wave.open(str(out_path), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(SAMPLE_RATE)
            for wav_path in scene_wavs:
                with wave.open(str(wav_path), "rb") as reader:
                    frames = reader.readframes(reader.getnframes())
                    duration = reader.getnframes() / float(SAMPLE_RATE)
                writer.writeframes(frames)
                writer.writeframes(silence)
                scene_durations.append(round(duration + SCENE_PAUSE_SECONDS, 3))

        return TTSResult(
            audio_path=out_path,
            provider=provider,
            scene_durations=scene_durations,
            scene_audio_paths=list(scene_wavs),
            reused_scenes=list(reused or []),
        )

    def _synthesize_offline(
        self,
        storyboard: Storyboard,
        work_dir: Path,
        reuse: dict[int, Path] | None = None,
    ) -> TTSResult:
        out_path = work_dir / "voiceover.wav"
        scene_durations: list[float] = []
        scene_paths: list[Path] = []
        reused: list[int] = []

        for idx, scene in enumerate(storyboard.scenes):
            dst = work_dir / f"scene_{idx}.wav"
            if self._try_reuse(reuse, idx, dst):
                with wave.open(str(dst), "rb") as reader:
                    scene_durations.append(round(reader.getnframes() / float(SAMPLE_RATE), 3))
                scene_paths.append(dst)
                reused.append(idx)
                continue

            duration = scene.duration_seconds
            scene_durations.append(duration)
            count = int(duration * SAMPLE_RATE)
            attack = int(0.4 * SAMPLE_RATE)
            release = int(0.5 * SAMPLE_RATE)
            samples = array("h")
            for i in range(count):
                t = i / SAMPLE_RATE
                envelope = 1.0
                if i < attack:
                    envelope = i / attack
                elif i > count - release:
                    envelope = max(0.0, (count - i) / release)
                pad = (
                    0.07 * math.sin(2 * math.pi * 55.0 * t)
                    + 0.035 * math.sin(2 * math.pi * 110.0 * t)
                    + 0.02 * math.sin(2 * math.pi * 164.81 * t)
                )
                bell = 0.0
                if t < 0.8:
                    bell = 0.06 * math.exp(-4.0 * t) * math.sin(2 * math.pi * 220.0 * t)
                sample = int(max(-1.0, min(1.0, (pad + bell) * envelope)) * 32767)
                samples.append(sample)
            with wave.open(str(dst), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(SAMPLE_RATE)
                writer.writeframes(samples.tobytes())
            scene_paths.append(dst)

        return self._assemble_scenes(scene_paths, out_path, "offline_ambient", reused)
