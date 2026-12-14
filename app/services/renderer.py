import math
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter

from app.config import Settings, get_settings
from app.schemas import SceneType, Storyboard
from app.services.poster_renderer import PosterRenderer

CRIMSON = (225, 29, 46)
CRIMSON_BRIGHT = (255, 61, 82)


class VideoRenderer:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        self.width = self.settings.video_width
        self.height = self.settings.video_height
        self.fps = self.settings.video_fps
        self.poster = PosterRenderer(self.settings)

    def render_video(
        self,
        storyboard: Storyboard,
        audio_path: Path,
        scene_durations: list[float],
        work_dir: Path,
        out_path: Path,
        scene_backgrounds: list[Path] | None = None,
        concept: str | None = None,
        reuse_segments: dict[int, Path] | None = None,
        motion_profile: str = "dynamic",
        transition: str = "cut",
    ) -> Path:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fallback_bg = work_dir / "background.png"
        self._create_background(fallback_bg)

        label = concept or storyboard.title.split(":")[0]
        segment_paths: list[Path] = []
        elapsed = 0.0
        total_duration = sum(scene_durations)

        for idx, (scene, duration) in enumerate(zip(storyboard.scenes, scene_durations)):
            segment_path = work_dir / f"segment_{idx}.mp4"
            cached = reuse_segments.get(idx) if reuse_segments else None
            if cached and cached.exists() and cached.resolve() != segment_path.resolve():
                shutil.copy2(cached, segment_path)
                segment_paths.append(segment_path)
                elapsed += duration
                continue
            if cached and cached.exists() and cached.resolve() == segment_path.resolve():
                segment_paths.append(segment_path)
                elapsed += duration
                continue

            bg_path = fallback_bg
            if scene_backgrounds and idx < len(scene_backgrounds) and scene_backgrounds[idx].exists():
                bg_path = scene_backgrounds[idx]

            overlay_path = work_dir / f"overlay_{idx}.png"
            progress = (elapsed + duration / 2) / total_duration
            self.poster.render_video_overlay(
                caption=scene.caption,
                tag=scene.diagram_label,
                concept=label,
                scene_index=idx,
                total_scenes=len(storyboard.scenes),
                progress=progress,
                is_hook=scene.scene_type == SceneType.HOOK,
                out_path=overlay_path,
            )

            self._render_segment(
                bg_path,
                overlay_path,
                scene.scene_type,
                duration,
                segment_path,
                beat_index=idx,
                motion_profile=motion_profile,
                transition=transition,
            )
            segment_paths.append(segment_path)
            elapsed += duration

        self._concat_segments(segment_paths, audio_path, total_duration, work_dir / "concat.txt", out_path)
        return out_path

    def _create_background(self, out_path: Path) -> None:
        base_w, base_h = 1440, 2560
        img = Image.new("RGB", (base_w, base_h))
        pixels = img.load()
        for y in range(base_h):
            t = y / base_h
            r = int(9 + 16 * t)
            g = int(11 + 4 * t)
            b = int(17 + 8 * t)
            for x in range(base_w):
                dist = math.hypot((x - base_w / 2) / 620, (y - 960) / 680)
                glow = max(0.0, 1.0 - dist) ** 2.2
                pixels[x, y] = (
                    min(255, int(r + 95 * glow)),
                    min(255, int(g + 10 * glow)),
                    min(255, int(b + 22 * glow)),
                )

        emblem = Image.new("RGBA", (base_w, base_h), (0, 0, 0, 0))
        edraw = ImageDraw.Draw(emblem)
        cx, cy = base_w // 2, 960
        edraw.ellipse((cx - 420, cy - 420, cx + 420, cy + 420), outline=(*CRIMSON, 80), width=4)
        edraw.ellipse((cx - 350, cy - 350, cx + 350, cy + 350), outline=(255, 255, 255, 28), width=2)
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            x1, y1 = cx + 440 * math.cos(rad), cy + 440 * math.sin(rad)
            x2, y2 = cx + 470 * math.cos(rad), cy + 470 * math.sin(rad)
            edraw.line([(x1, y1), (x2, y2)], fill=(*CRIMSON_BRIGHT, 140), width=4)

        blurred = emblem.filter(ImageFilter.GaussianBlur(radius=18))
        img = Image.alpha_composite(img.convert("RGBA"), blurred)
        img = Image.alpha_composite(img, emblem)
        img.convert("RGB").save(out_path)

    def _render_segment(
        self,
        bg_path: Path,
        overlay_path: Path,
        scene_type: SceneType,
        duration: float,
        out_path: Path,
        beat_index: int = 0,
        motion_profile: str = "dynamic",
        transition: str = "cut",
    ) -> None:
        frames = max(2, round(duration * self.fps))
        span = max(1, frames - 1)

        if motion_profile == "static":
            zoom_expr = "1.04"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif scene_type == SceneType.HOOK:
            zoom_expr = f"1.0+0.12*on/{span}"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif scene_type == SceneType.CTA:
            zoom_expr = f"1.12-0.12*on/{span}"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif beat_index % 2 == 1:
            zoom_expr = f"1.10-0.08*on/{span}"
            x_expr = f"(iw-iw/zoom)*(0.25+0.50*on/{span})"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            zoom_expr = f"1.0+0.09*on/{span}"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = f"(ih-ih/zoom)*(0.60-0.20*on/{span})"

        fade_chain = (
            ",fade=t=in:st=0:d=0.20"
            if transition == "fade"
            else ""
        )
        filter_graph = (
            f"[0:v]scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,"
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={self.width}x{self.height}:fps={self.fps}[bg];"
            f"[bg][1:v]overlay=0:0{fade_chain},format=yuv420p[v]"
        )

        subprocess.run(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", str(bg_path),
                "-loop", "1", "-i", str(overlay_path),
                "-filter_complex", filter_graph,
                "-map", "[v]",
                "-frames:v", str(frames),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-r", str(self.fps),
                str(out_path),
            ],
            check=True,
        )

    def _concat_segments(
        self,
        segment_paths: list[Path],
        audio_path: Path,
        total_duration: float,
        concat_file: Path,
        out_path: Path,
    ) -> None:
        concat_file.write_text(
            "".join(f"file '{p.name}'\n" for p in segment_paths),
            encoding="utf-8",
        )
        subprocess.run(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-i", str(audio_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-t", f"{total_duration:.3f}",
                "-movflags", "+faststart",
                str(out_path),
            ],
            check=True,
        )
