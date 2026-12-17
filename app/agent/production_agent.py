import asyncio
import json
import shutil
from pathlib import Path

from app.agent.art_director import LessonArtDirector
from app.agent.verifier import QualityVerifier
from app.config import Settings, get_settings
from app.schemas import LessonPackage, ProductionResult, VisualBrief
from app.services.image_generator import CinematicImageService
from app.services.poster_renderer import PosterRenderer
from app.services.renderer import VideoRenderer
from app.services.tts import TTSService


class ProductionAgent:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.art_director = LessonArtDirector(self.settings)
        self.image_service = CinematicImageService(self.settings)
        self.poster = PosterRenderer(self.settings)
        self.verifier = QualityVerifier(self.settings)
        self.tts = TTSService(self.settings)
        self.renderer = VideoRenderer(self.settings)

    async def produce(
        self,
        lesson: LessonPackage,
        work_dir: Path,
        seed: int | None = None,
        illustrate_scenes: bool = True,
        reuse_scene_images: dict[int, Path] | None = None,
        reuse_scene_audio: dict[int, Path] | None = None,
        reuse_segments: dict[int, Path] | None = None,
        render_work_dir: Path | None = None,
        video_filename: str = "final.mp4",
        skip_poster: bool = False,
        transition: str = "cut",
        motion_profile: str = "dynamic",
    ) -> ProductionResult:
        frames_dir = work_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        video_dir = render_work_dir or (frames_dir / "video")
        video_dir.mkdir(parents=True, exist_ok=True)
        reuse_scene_images = reuse_scene_images or {}
        reuse_segments = reuse_segments or {}

        storyboard = lesson.to_storyboard()
        (work_dir / "storyboard.json").write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")
        # Narration depends only on the storyboard: synthesize it while images are generated.
        tts_task = asyncio.create_task(
            self.tts.synthesize_storyboard(storyboard, work_dir, reuse=reuse_scene_audio)
        )
        try:
            return await self._produce_with_tts(
                lesson, work_dir, frames_dir, video_dir, storyboard, tts_task, seed, illustrate_scenes,
                reuse_scene_images, reuse_segments, video_filename, skip_poster, transition, motion_profile,
            )
        finally:
            if not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001 - already failing upstream
                    pass

    async def _produce_with_tts(
        self,
        lesson: LessonPackage,
        work_dir: Path,
        frames_dir: Path,
        video_dir: Path,
        storyboard,
        tts_task: "asyncio.Task",
        seed: int | None,
        illustrate_scenes: bool,
        reuse_scene_images: dict[int, Path],
        reuse_segments: dict[int, Path],
        video_filename: str,
        skip_poster: bool,
        transition: str,
        motion_profile: str,
    ) -> ProductionResult:
        image_path = work_dir / "tiktok_lesson.png"
        providers: list[str] = []
        if not skip_poster or not image_path.exists():
            brief = await self.art_director.direct(lesson)
            (work_dir / "visual_brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
            plate = await self.image_service.generate_base_plate(brief, frames_dir, seed=seed)
            self.poster.render_poster(plate.image, lesson, brief, image_path, frames_dir)
            providers.append(plate.provider)
        manifest_path = frames_dir / "layout_manifest.json"
        checks = self.verifier.verify(image_path, lesson, manifest_path) if image_path.exists() and manifest_path.exists() else []

        scene_backgrounds: list[Path] = []
        reused_images: list[int] = []
        generated_images: list[int] = []
        if illustrate_scenes:
            pending_indices = [
                idx for idx in range(len(lesson.beats))
                if idx not in reuse_scene_images or not Path(reuse_scene_images[idx]).exists()
            ]
            scene_briefs = None
            if pending_indices:
                scene_briefs = await self.art_director.direct_scenes(lesson)
                (work_dir / "scene_briefs.json").write_text(
                    "[" + ",\n".join(b.model_dump_json(indent=2) for b in scene_briefs) + "\n]\n",
                    encoding="utf-8",
                )
            # Bounded concurrency: anonymous Pollinations allows 1 request/IP, OpenAI allows more.
            semaphore = asyncio.Semaphore(max(1, self.settings.image_concurrency))

            async def render_scene(idx: int) -> tuple[Path, str | None]:
                scene_img = frames_dir / f"scene_{idx}.png"
                cached = reuse_scene_images.get(idx)
                if idx not in pending_indices and cached and cached.exists():
                    if cached.resolve() != scene_img.resolve():
                        shutil.copy2(cached, scene_img)
                    return scene_img, None
                assert scene_briefs is not None
                scene_brief = scene_briefs[idx]
                scene_seed = (seed + idx + 1) if seed is not None else None
                async with semaphore:
                    scene_plate = await self.image_service.generate_base_plate(
                        scene_brief, frames_dir / f"scene_{idx}", seed=scene_seed
                    )
                await asyncio.to_thread(self._save_scene_image, scene_plate.image, scene_brief, scene_img)
                return scene_img, scene_plate.provider

            results = await asyncio.gather(*(render_scene(idx) for idx in range(len(lesson.beats))))
            for idx, (scene_img, provider) in enumerate(results):
                scene_backgrounds.append(scene_img)
                if provider is None:
                    reused_images.append(idx)
                else:
                    providers.append(provider)
                    generated_images.append(idx)

        tts_result = await tts_task
        video_path = work_dir / video_filename
        self.renderer.render_video(
            storyboard=storyboard,
            audio_path=tts_result.audio_path,
            scene_durations=tts_result.scene_durations,
            work_dir=video_dir,
            out_path=video_path,
            scene_backgrounds=scene_backgrounds or None,
            concept=lesson.concept,
            reuse_segments=reuse_segments,
            motion_profile=motion_profile,
            transition=transition,
        )

        manifest = {
            "lesson_title": lesson.title,
            "video_path": str(video_path.resolve()),
            "generated_scene_images": generated_images,
            "reused_scene_images": reused_images,
            "generated_audio_scenes": [i for i in range(len(lesson.beats)) if i not in tts_result.reused_scenes],
            "reused_audio_scenes": tts_result.reused_scenes,
            "reused_segments": sorted(reuse_segments.keys()),
            "transition": transition,
            "motion_profile": motion_profile,
        }
        (work_dir / "assets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return ProductionResult(
            lesson=lesson,
            image_path=str(image_path.resolve()) if image_path.exists() else None,
            video_path=str(video_path.resolve()),
            scene_images=[str(p.resolve()) for p in scene_backgrounds],
            image_provider=providers[0] if providers and len(set(providers)) == 1 else ("mixed:" + ",".join(sorted(set(providers))) if providers else "reused"),
            tts_provider=tts_result.provider,
            quality_checks=checks,
            publish_status="pending_human_approval",
        )

    def _save_scene_image(self, image, brief: VisualBrief, out_path: Path) -> None:
        graded = self.poster._cinematic_grade(
            self.poster._cover_resize(image, brief.focal_point_y),
            upscaled=image.width < self.poster.width,
        )
        graded.save(out_path, format="PNG", optimize=True)
