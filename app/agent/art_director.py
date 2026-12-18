from app.agent.educator_persona import (
    ANIME_FILM_STYLE,
    ART_DIRECTOR_SYSTEM_PROMPT,
    SENSEI_CHARACTER_ANCHOR,
)
from app.agent.llm import LLMClient
from app.config import Settings, get_settings
from app.schemas import LessonPackage, VisualBrief


class LessonArtDirector:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)

    async def direct(self, lesson: LessonPackage) -> VisualBrief:
        if self.llm.available:
            prompt = (
                f"Lesson concept: {lesson.concept}\nTitle: {lesson.title}\n"
                f"Diagram steps: {lesson.diagram_steps}\n"
                f"Draft cover scene idea:\n{lesson.anime_background_prompt}"
            )
            try:
                brief = await self.llm.complete_json(
                    VisualBrief,
                    ART_DIRECTOR_SYSTEM_PROMPT,
                    prompt,
                    temperature=0.65,
                    max_tokens=800,
                )
                return self._enforce_composition(brief)
            except Exception as exc:
                self.llm.offline_fallback("ArtDirector (cover)", exc)

        return self._brief_from_scene(lesson.anime_background_prompt)

    async def direct_scenes(self, lesson: LessonPackage) -> list[VisualBrief]:
        briefs: list[VisualBrief] = []
        for beat in lesson.beats:
            if self.llm.available:
                try:
                    prompt = (
                        f"Lesson concept: {lesson.concept}\nBeat type: {beat.beat_type.value}\n"
                        f"Narration: {beat.narration}\nDraft scene: {beat.visual_prompt}"
                    )
                    brief = await self.llm.complete_json(
                        VisualBrief,
                        ART_DIRECTOR_SYSTEM_PROMPT,
                        prompt,
                        temperature=0.65,
                        max_tokens=700,
                    )
                    briefs.append(self._enforce_composition(brief))
                    continue
                except Exception as exc:
                    self.llm.offline_fallback(f"ArtDirector (scene {len(briefs) + 1})", exc)
            briefs.append(self._brief_from_scene(beat.visual_prompt))
        return briefs

    @staticmethod
    def _brief_from_scene(scene: str) -> VisualBrief:
        clean_scene = scene.rstrip(". ")
        for suffix in ("no text, no watermark.", "no text, no watermark", "photorealistic,", "Vertical 9:16 anime cel-shaded frame"):
            clean_scene = clean_scene.replace(suffix, "")
        low = clean_scene.lower()
        parts = [clean_scene.strip(" ,")]
        if "cloak" not in low and "mentor" not in low:
            parts.append(f"featuring {SENSEI_CHARACTER_ANCHOR}")
        if "cel-shad" not in low and "anime" not in low:
            parts.append(ANIME_FILM_STYLE)
        parts.append(
            "main action centered in the middle band of the frame, darker atmospheric negative space in the "
            "upper third and lower third for clean typography"
        )
        prompt = ", ".join(parts)
        brief = VisualBrief(
            prompt=prompt,
            negative_prompt=(
                "text, letters, kanji, captions, subtitles, speech bubble, logo, watermark, signature, "
                "border, frame, photorealistic, 3d render, collage, split screen, UI panel, black boxes, "
                "extra fingers, deformed hands, duplicate character, flat lighting"
            ),
            focal_point_y=0.48,
            lighting_style="Dramatic volumetric crimson and amber rim light over deep slate shadows",
            color_palette=["#090B12", "#1E293B", "#E11D2E", "#F59E0B"],
        )
        return LessonArtDirector._enforce_composition(brief)

    @staticmethod
    def _enforce_composition(brief: VisualBrief) -> VisualBrief:
        prompt = brief.prompt.rstrip(". ")
        for required in ("no text", "no watermark", "no border"):
            if required not in prompt.lower():
                prompt = f"{prompt}, {required}"
        brief.prompt = prompt
        return brief
