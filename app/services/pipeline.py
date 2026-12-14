import re
from datetime import datetime, timezone

from app.agent.educator_agent import EducatorAgent
from app.config import Settings, get_settings
from app.schemas import VideoCreateResponse
from app.services.tts import TTSService
from app.services.renderer import VideoRenderer


class VideoPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.educator = EducatorAgent(self.settings)
        self.tts = TTSService(self.settings)
        self.renderer = VideoRenderer(self.settings)

    async def generate(self, topic: str, target_duration_seconds: int = 30) -> VideoCreateResponse:
        slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:40] or "video"
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{slug}"
        work_dir = self.settings.output_dir / run_id
        work_dir.mkdir(parents=True, exist_ok=True)

        lesson_result = await self.educator.generate_lesson(topic, target_duration_seconds)
        lesson = lesson_result.lesson
        (work_dir / "lesson.json").write_text(lesson.model_dump_json(indent=2), encoding="utf-8")

        storyboard = lesson.to_storyboard()
        (work_dir / "storyboard.json").write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

        tts_result = await self.tts.synthesize_storyboard(storyboard, work_dir)
        video_path = work_dir / "final.mp4"
        self.renderer.render_video(
            storyboard=storyboard,
            audio_path=tts_result.audio_path,
            scene_durations=tts_result.scene_durations,
            work_dir=work_dir / "frames",
            out_path=video_path,
            concept=lesson.concept,
        )

        return VideoCreateResponse(
            storyboard=storyboard,
            video_path=str(video_path.resolve()),
            audio_path=str(tts_result.audio_path.resolve()),
            tts_provider=tts_result.provider,
        )
