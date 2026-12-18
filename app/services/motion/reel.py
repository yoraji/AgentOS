"""Motion-graphics reel pipeline: spec -> voice + timeline -> parallel frame render -> MP4."""

import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg

from app.services.motion.arc import STAGE_MUSIC
from app.services.motion.audio import mix_soundtrack
from app.services.motion.canvas import HEIGHT, WIDTH
from app.services.motion.scenes import render_frame
from app.services.motion.spec import ReelSpec
from app.services.motion.timeline import Timeline, build_timeline

FPS = 30
DEFAULT_SPEC = Path(__file__).parent / "reels" / "octopus.json"


@dataclass(frozen=True)
class ReelResult:
    video_path: Path
    cover_path: Path
    duration: float
    voice_provider: str


def load_spec(path: Path | None = None) -> ReelSpec:
    return ReelSpec.model_validate_json((path or DEFAULT_SPEC).read_text(encoding="utf-8"))


def _render_chunk(timeline: Timeline, first: int, last: int, out_path: Path, ss: int) -> Path:
    """Runs in a worker process: draw frames [first, last) straight into an H.264 segment."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-threads", "2",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        str(out_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for n in range(first, last):
            process.stdin.write(render_frame(timeline, n / FPS, ss).tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed on frames {first}-{last} (exit {code})")
    return out_path


def render_reel(spec: ReelSpec, out_dir: Path, workers: int | None = None, ss: int = 2) -> ReelResult:
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reel_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    timeline = build_timeline(spec, work_dir)
    frames = math.ceil(timeline.duration * FPS)
    workers = workers or max(1, min(12, (os.cpu_count() or 2) - 2))
    chunk = max(15, math.ceil(frames / (workers * 2)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_render_chunk, timeline, start, min(frames, start + chunk), work_dir / f"seg_{i:03d}.mp4", ss)
            for i, start in enumerate(range(0, frames, chunk))
        ]
        soundtrack = mix_soundtrack(
            timeline.narration_path, work_dir / "soundtrack.wav", timeline.duration,
            transition_times=[s.start for s in timeline.scenes[1:]],
            hit_times=[cue for s in timeline.scenes for cue in s.cues],
            music=spec.music,
            sections=[(s.start, STAGE_MUSIC.get(s.stage, 1.0)) for s in timeline.scenes],
        )
        segments = [f.result() for f in futures]

    # Relative names keep the concat list safe for any folder name (quotes, spaces).
    concat = work_dir / "segments.txt"
    concat.write_text("".join(f"file '{p.name}'\n" for p in segments), encoding="utf-8")
    video_path = out_dir / "reel.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat), "-i", str(soundtrack),
            "-map", "0:v", "-map", "1:a", "-c:v", "copy",
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-shortest", "-movflags", "+faststart", str(video_path),
        ],
        check=True,
    )

    cover_path = out_dir / "cover.png"
    first = timeline.scenes[0]
    render_frame(timeline, first.start + (first.end - first.start) * 0.6, ss).save(cover_path)
    caption = f"{spec.title}\n\n{' '.join(spec.hashtags)}\n"
    if spec.sources:
        caption += "\nSources:\n" + "\n".join(spec.sources) + "\n"
    (out_dir / "caption.txt").write_text(caption, encoding="utf-8")
    (out_dir / "timeline.json").write_text(json.dumps([
        {"kind": s.spec.kind, "stage": s.stage, "voice_rate": s.voice_rate, "start": round(s.start, 3), "end": round(s.end, 3),
         "words": [[w.text, round(w.start, 3)] for w in s.words]} for s in timeline.scenes
    ], indent=2), encoding="utf-8")
    return ReelResult(video_path, cover_path, timeline.duration, timeline.voice_provider)
