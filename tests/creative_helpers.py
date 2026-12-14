import math
import subprocess
import wave
from array import array
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw


def make_image(path: Path, palette: tuple[tuple[int, int, int], tuple[int, int, int]], motif: str = "circle") -> Path:
    w, h = 360, 640
    img = Image.new("RGB", (w, h))
    px = img.load()
    c1, c2 = palette
    for y in range(h):
        for x in range(w):
            t = (x / w + y / h) / 2
            px[x, y] = tuple(int(c1[k] * (1 - t) + c2[k] * t) for k in range(3))
    draw = ImageDraw.Draw(img)
    if motif == "circle":
        draw.ellipse((70, 180, 290, 400), outline=(245, 195, 115), width=12)
        draw.ellipse((120, 230, 240, 350), fill=(225, 29, 46))
    elif motif == "bars":
        for i in range(5):
            y = 140 + i * 70
            draw.rectangle((60, y, 300 - i * 30, y + 32), fill=(245, 195, 115))
    elif motif == "triangle":
        draw.polygon([(180, 140), (310, 420), (50, 420)], outline=(245, 195, 115), width=14)
        draw.line((60, 480, 300, 200), fill=(225, 29, 46), width=16)
    elif motif == "grid":
        for x in range(60, 320, 50):
            draw.line((x, 140, x, 460), fill=(225, 29, 46), width=6)
        for y in range(140, 480, 50):
            draw.line((60, y, 300, y), fill=(245, 195, 115), width=6)
    img.save(path)
    return path


def write_wav(
    path: Path,
    segments: list[tuple[float, str]],
    sample_rate: int = 24000,
) -> tuple[Path, list[float]]:
    samples = array("h")
    durations: list[float] = []
    for dur, kind in segments:
        count = int(dur * sample_rate)
        durations.append(dur)
        if kind == "silence":
            samples.extend([0] * count)
        elif kind == "speech_like":
            for i in range(count):
                t = i / sample_rate
                syllable = 0.5 + 0.5 * math.sin(2 * math.pi * 4.2 * t)
                carrier = (
                    0.45 * math.sin(2 * math.pi * 180 * t)
                    + 0.30 * math.sin(2 * math.pi * 720 * t)
                    + 0.20 * math.sin(2 * math.pi * 1900 * t)
                )
                samples.append(int(max(-1.0, min(1.0, carrier * syllable * 0.6)) * 32767))
        elif kind == "clipped":
            for i in range(count):
                t = i / sample_rate
                val = 1.0 if math.sin(2 * math.pi * 220 * t) >= 0 else -1.0
                samples.append(int(val * 32767))
        else:
            for i in range(count):
                t = i / sample_rate
                pad = 0.07 * math.sin(2 * math.pi * 55 * t) + 0.035 * math.sin(2 * math.pi * 110 * t)
                samples.append(int(pad * 32767))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path, durations


def build_video(
    work_dir: Path,
    scenes: list[dict],
    out_name: str = "final.mp4",
    audio_kind: str = "speech_like",
    fade: bool = False,
    write_storyboard: bool = True,
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    segment_paths: list[Path] = []
    audio_segments: list[tuple[float, str]] = []

    for idx, spec in enumerate(scenes):
        dur = float(spec.get("duration", 3.0))
        audio_segments.append((dur, spec.get("audio", audio_kind)))
        seg = work_dir / f"seg_{idx}.mp4"
        segment_paths.append(seg)
        if spec.get("image") is not None:
            img_path = Path(spec["image"])
            if spec.get("static"):
                vf = "scale=360:640"
            else:
                vf = (
                    f"scale=540:960,zoompan=z='min(1.0+0.08*on/{max(2, int(dur * 12))},1.08)':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={max(2, int(dur * 12))}:s=360x640:fps=12"
                )
            cmd = [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", str(img_path),
                "-vf", vf, "-frames:v", str(max(2, int(dur * 12))),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "12", str(seg),
            ]
        else:
            color = spec.get("color", "black")
            cmd = [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={color}:s=360x640:r=12:d={dur}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg),
            ]
        if fade:
            frames = max(2, int(dur * 12))
            cmd[cmd.index("-c:v"):cmd.index("-c:v")] = [
                "-vf", f"fade=t=in:st=0:d=0.25,fade=t=out:st={max(0.0, dur - 0.25):.3f}:d=0.25"
            ]
        subprocess.run(cmd, check=True)

    concat_file = work_dir / "concat.txt"
    concat_file.write_text("".join(f"file '{p.name}'\n" for p in segment_paths), encoding="utf-8")
    wav_path, _ = write_wav(work_dir / "voiceover.wav", audio_segments)
    out_path = work_dir / out_name
    subprocess.run(
        [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_path),
        ],
        check=True,
    )
    if write_storyboard:
        import json

        (work_dir / "storyboard.json").write_text(
            json.dumps(
                {
                    "topic": "Synthetic test",
                    "title": "Synthetic Test",
                    "scenes": [
                        {
                            "scene_type": s.get("scene_type", "lesson"),
                            "narration": s.get("narration", "This is a test narration sentence."),
                            "caption": s.get("caption", "Test caption"),
                            "visual_prompt": "anime mentor in a dark dojo with a glowing scroll, no text, no watermark",
                            "duration_seconds": float(s.get("duration", 3.0)),
                        }
                        for s in scenes
                    ],
                    "hashtags": ["#Test", "#AI", "#Learn"],
                    "is_aigc": True,
                }
            ),
            encoding="utf-8",
        )
    return out_path
