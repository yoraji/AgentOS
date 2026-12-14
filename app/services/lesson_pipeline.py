import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import ImageFilter

from app.agent.art_director import LessonArtDirector
from app.agent.educator_agent import EducatorAgent
from app.agent.verifier import QualityVerifier
from app.config import Settings, get_settings
from app.schemas import LessonImageResponse, LessonPackage, QualityCheck, VisualBrief
from app.services.character_service import CharacterService
from app.services.image_generator import BasePlateResult, CinematicImageService
from app.services.poster_renderer import PosterRenderer


class LessonPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.educator = EducatorAgent(self.settings)
        self.art_director = LessonArtDirector(self.settings)
        self.character = CharacterService(self.settings)
        self.image_service = CinematicImageService(self.settings)
        self.poster = PosterRenderer(self.settings)
        self.verifier = QualityVerifier(self.settings)

    async def generate(
        self,
        topic: str,
        target_duration_seconds: int = 30,
        audience_level: str = "beginner",
        max_revisions: int = 2,
        seed: int | None = None,
    ) -> LessonImageResponse:
        slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:36] or "lesson"
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-lesson-{slug}"
        work_dir = self.settings.output_dir / run_id
        frames_dir = work_dir / "frames"
        work_dir.mkdir(parents=True, exist_ok=True)

        write_result = await self.educator.generate_lesson(
            topic=topic,
            target_duration_seconds=target_duration_seconds,
            audience_level=audience_level,
            max_revisions=max_revisions,
            seed=seed,
        )
        lesson = write_result.lesson
        (work_dir / "lesson.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")

        brief = await self.art_director.direct(lesson)
        (work_dir / "visual_brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")

        plate = await self.image_service.generate_base_plate(brief, frames_dir, seed=seed)
        image_path = work_dir / "tiktok_lesson.png"
        self.poster.render_poster(plate.image, lesson, brief, image_path, frames_dir)

        checks = self.verifier.verify(image_path, lesson, frames_dir / "layout_manifest.json")
        plate, brief, checks = await self._self_heal_if_needed(
            plate, brief, lesson, image_path, frames_dir, checks
        )

        (work_dir / "quality_report.json").write_text(
            "[" + ",\n".join(check.model_dump_json(indent=2) for check in checks) + "\n]\n",
            encoding="utf-8",
        )

        return LessonImageResponse(
            lesson=lesson,
            image_path=str(image_path.resolve()),
            width=self.settings.video_width,
            height=self.settings.video_height,
            image_provider=plate.provider,
            revisions_used=write_result.revisions_used,
            critiques=write_result.critiques,
            quality_checks=checks,
        )

    async def _self_heal_if_needed(
        self,
        plate: BasePlateResult,
        brief: VisualBrief,
        lesson: LessonPackage,
        image_path: Path,
        frames_dir: Path,
        checks: list[QualityCheck],
    ) -> tuple[BasePlateResult, VisualBrief, list[QualityCheck]]:
        failed = {check.name for check in checks if not check.passed}
        if not failed:
            return plate, brief, checks

        if "subject_detail_sharpness" in failed:
            sharpened = plate.image.filter(ImageFilter.UnsharpMask(radius=2.0, percent=140, threshold=1))
            plate = BasePlateResult(image=sharpened, provider=plate.provider, raw_path=plate.raw_path)

        if "centered_subject_unobstructed" in failed:
            brief = brief.model_copy(update={"focal_point_y": 0.44})

        self.poster.render_poster(plate.image, lesson, brief, image_path, frames_dir)
        checks = self.verifier.verify(image_path, lesson, frames_dir / "layout_manifest.json")
        return plate, brief, checks
