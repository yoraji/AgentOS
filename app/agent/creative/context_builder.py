from dataclasses import dataclass
from pathlib import Path

from app.agent.creative.contracts import EvaluationContext, EvaluationRubric
from app.agent.creative.models import CreativePolicy, VideoAnalysisReport
from app.agent.creative.policy import load_policy
from app.agent.creative.rubric import DEFAULT_RUBRIC
from app.agent.creative.video_analyzer import VideoAnalyzer
from app.config import Settings, get_settings
from app.schemas import (
    AudienceAssessment,
    LessonPackage,
    ProductionResult,
    QualityReport,
    ResearchBrief,
    Storyboard,
)

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"})


@dataclass
class EvaluationBundle:
    context: EvaluationContext
    analysis: VideoAnalysisReport
    lesson: LessonPackage | None
    storyboard: Storyboard | None
    brief: ResearchBrief | None
    quality: QualityReport | None
    audience: AudienceAssessment | None
    production: ProductionResult | None


class EvaluationContextBuilder:
    def __init__(
        self,
        settings: Settings | None = None,
        analyzer: VideoAnalyzer | None = None,
        rubric: EvaluationRubric | None = None,
        policy: CreativePolicy | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.rubric = rubric or DEFAULT_RUBRIC
        self.policy = policy or load_policy(self.settings.creative_policy_path)
        self.analyzer = analyzer or VideoAnalyzer(self.settings, self.policy)

    @staticmethod
    def validate_video_path(video_path: Path | str) -> Path:
        raw = str(video_path).strip()
        if not raw:
            raise ValueError("Video path must not be empty")
        if "://" in raw:
            raise ValueError("Remote URLs are not supported; provide a local video file path")
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Video path is not a regular file: {path}")
        if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported media extension '{path.suffix or '(none)'}'; supported: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
            )
        return path

    async def build(
        self,
        video_path: Path | str,
        *,
        profile_id: str | None = None,
        require_narration: bool = False,
        work_dir: Path | None = None,
        version: int = 1,
    ) -> EvaluationBundle:
        path = self.validate_video_path(video_path)
        analysis = await self.analyzer.analyze(path, work_dir=work_dir)
        run_dir = path.parent

        lesson = self._load_json(run_dir / "lesson.json", LessonPackage) or self._load_json(run_dir / "script.json", LessonPackage)
        storyboard = self._load_json(run_dir / "storyboard.json", Storyboard)
        brief = self._load_json(run_dir / "research_brief.json", ResearchBrief)
        quality = self._load_latest_quality(run_dir)
        audience = self._load_json(run_dir / "audience_assessment.json", AudienceAssessment)
        production = self._load_json(run_dir / "production_result.json", ProductionResult)

        missing: list[str] = []
        if lesson is None and storyboard is None:
            missing.append("script_unavailable")
        if not analysis.captions:
            missing.append("caption_metadata_unavailable")
        if brief is None and quality is None:
            missing.append("research_evidence_unavailable")
        if audience is None:
            missing.extend(
                ["target_audience_unspecified", "content_objective_unspecified", "intended_emotional_effect_unspecified"]
            )
        if analysis.transcript is None and analysis.audio.has_audio_stream:
            missing.append("speech_transcript_unavailable")
        if production is None:
            missing.append("narration_provider_unknown")

        pillar = (lesson.content_pillar if lesson else None) or (audience.content_pillar if audience else None)
        resolved_profile = profile_id or (pillar.value if pillar else "general_story")
        self.rubric.get_profile(resolved_profile)

        if lesson is not None:
            topic = lesson.topic
            script_text = lesson.full_narration
            creative_direction = lesson.anime_background_prompt[:600]
        elif storyboard is not None:
            topic = storyboard.topic
            script_text = " ".join(s.narration.strip() for s in storyboard.scenes if s.narration.strip())
            creative_direction = storyboard.scenes[0].visual_prompt[:600] if storyboard.scenes else "Not specified"
        elif brief is not None:
            topic = brief.topic
            script_text = ""
            creative_direction = "Not specified (no storyboard or lesson available)"
        else:
            topic = f"Untitled video ({path.stem[:80]})"
            script_text = ""
            creative_direction = "Not specified (no run metadata available)"

        if audience is not None:
            objective = audience.audience_problem
            target_audience = audience.target_audience
            emotional_effect = audience.emotional_angle
        elif brief is not None:
            objective = f"Present verified research: {brief.title}"[:500]
            target_audience = brief.audience_relevance[:300]
            emotional_effect = "Not specified (no audience_assessment.json)"
        else:
            objective = "Not specified (no run metadata available)"
            target_audience = "Not specified (no audience_assessment.json)"
            emotional_effect = "Not specified (no audience_assessment.json)"

        target_duration = (
            float(lesson.target_duration_seconds)
            if lesson and lesson.target_duration_seconds
            else max(1.0, round(analysis.duration_seconds, 3))
        )
        tts_provider = production.tts_provider if production else None
        must_speak = (
            require_narration
            or self.policy.require_narration
            or bool(tts_provider and tts_provider != "offline_ambient")
        )

        caption_meta: list[dict[str, str | int | float]] = [
            {
                "scene_index": c.scene_index,
                "start_seconds": c.start_seconds,
                "end_seconds": c.end_seconds,
                "text": c.text,
                "word_count": c.word_count,
                "chars_per_second": c.chars_per_second or 0.0,
                "safe_zone_source": c.safe_zone_source,
            }
            for c in analysis.captions
        ]

        context = EvaluationContext(
            context_id=f"ctx_{analysis.analysis_id[4:]}_v{version}",
            video_id=analysis.video_id,
            version=version,
            topic=topic[:300],
            objective=objective[:500],
            target_audience=target_audience[:300],
            content_pillar=pillar,
            profile_id=resolved_profile,
            target_duration_seconds=target_duration,
            intended_emotional_effect=emotional_effect[:300],
            creative_direction=creative_direction[:600],
            script_text=script_text[:20000],
            transcript_text=analysis.transcript.text[:20000] if analysis.transcript else None,
            video_ref=str(path),
            audio_ref=str(run_dir / "voiceover.wav") if (run_dir / "voiceover.wav").exists() else None,
            artifact_sha256=analysis.sha256,
            research_summary=brief.summary if brief else None,
            verified_claims=[c.claim for c in brief.verified_claims] if brief else [],
            rubric_version=self.rubric.rubric_version,
            constraints=[
                "Mandatory human approval before publishing",
                "Scores are ordinal rubric ratings, not probabilities or virality predictions",
            ],
            video_duration_seconds=analysis.duration_seconds,
            video_width=analysis.width,
            video_height=analysis.height,
            video_fps=analysis.fps,
            scene_boundaries=[(s.start_seconds, s.end_seconds) for s in analysis.scenes],
            narration_provider=tts_provider,
            caption_metadata=caption_meta,
            require_narration=must_speak,
            missing_information=list(dict.fromkeys(missing)),
        )
        return EvaluationBundle(
            context=context,
            analysis=analysis,
            lesson=lesson,
            storyboard=storyboard,
            brief=brief,
            quality=quality,
            audience=audience,
            production=production,
        )

    @staticmethod
    def _load_json(path: Path, model_cls: type):
        if not path.exists():
            return None
        try:
            return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    @classmethod
    def _load_latest_quality(cls, run_dir: Path) -> QualityReport | None:
        for path in sorted(run_dir.glob("quality_report_*.json"), reverse=True):
            loaded = cls._load_json(path, QualityReport)
            if loaded is not None:
                return loaded
        return None
