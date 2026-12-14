import random
import re
from dataclasses import dataclass, field

from app.agent.critic import LessonCriticAgent
from app.agent.educator_persona import (
    AI_CURRICULUM,
    ANIME_FILM_STYLE,
    BEAT_VISUALS,
    EDUCATOR_SYSTEM_PROMPT,
    GENERIC_AI_ENTRY,
    LESSON_PLANNER_PROMPT,
    SENSEI_CHARACTER_ANCHOR,
)
from app.agent.llm import LLMClient
from app.agent.prompt_utils import normalize_lesson_payload, normalize_visual_prompt
from app.config import Settings, get_settings
from app.schemas import LessonBeat, LessonBeatType, LessonCritique, LessonPackage, LessonPlan

WORDS_PER_SECOND = 2.25


@dataclass
class LessonWriteResult:
    lesson: LessonPackage
    revisions_used: int
    critiques: list[LessonCritique] = field(default_factory=list)


class EducatorAgent:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)
        self.critic = LessonCriticAgent(self.settings)

    async def generate_lesson(
        self,
        topic: str,
        target_duration_seconds: int = 30,
        audience_level: str = "beginner",
        max_revisions: int = 2,
        seed: int | None = None,
    ) -> LessonWriteResult:
        rng = random.Random(seed)
        plan, entry = await self._plan_lesson(topic, target_duration_seconds, audience_level)

        critiques: list[LessonCritique] = []
        draft = await self._draft_lesson(topic, plan, entry, target_duration_seconds, audience_level, rng)

        for attempt in range(max_revisions + 1):
            critique = await self.critic.review(draft, target_duration_seconds)
            critiques.append(critique)
            if critique.approved or attempt == max_revisions:
                break
            draft = await self._draft_lesson(
                topic,
                plan,
                entry,
                target_duration_seconds,
                audience_level,
                rng,
                critique=critique,
                previous=draft,
            )

        draft = self._apply_guardrails(draft)
        return LessonWriteResult(lesson=draft, revisions_used=len(critiques) - 1, critiques=critiques)

    async def _plan_lesson(
        self,
        topic: str,
        target_duration_seconds: int,
        audience_level: str,
    ) -> tuple[LessonPlan, dict[str, object] | None]:
        if self.llm.available:
            prompt = (
                f"AI topic: '{topic}'\nTarget duration: {target_duration_seconds} seconds.\n"
                f"Audience level: {audience_level} (students and young professionals in Europe).\n"
                "Design the direct-explainer lesson plan."
            )
            plan = await self.llm.complete_json(
                LessonPlan,
                LESSON_PLANNER_PROMPT,
                prompt,
                temperature=0.5,
                max_tokens=800,
            )
            return plan, None

        entry = self._match_curriculum(topic)
        plan = LessonPlan(
            concept=str(entry["concept"]),
            common_misconception=str(entry["misconception"]),
            plain_definition=str(entry["definition"]),
            sensei_metaphor=str(entry["metaphor"]),
            concrete_example=str(entry["example"]),
            key_takeaway=str(entry["takeaway"]),
            diagram_steps=[str(s) for s in entry["diagram_steps"]],  # type: ignore[index]
        )
        return plan, entry

    async def _draft_lesson(
        self,
        topic: str,
        plan: LessonPlan,
        entry: dict[str, object] | None,
        target_duration_seconds: int,
        audience_level: str,
        rng: random.Random,
        critique: LessonCritique | None = None,
        previous: LessonPackage | None = None,
    ) -> LessonPackage:
        if self.llm.available:
            feedback = ""
            if critique and previous:
                feedback = (
                    "\n\nEditor critique of your previous draft — fix every issue:\n"
                    f"{critique.model_dump_json(indent=2)}\nPrevious draft:\n{previous.model_dump_json(indent=2)}"
                )
            prompt = (
                f"AI topic: '{topic}'\nTarget duration: {target_duration_seconds} seconds.\n"
                f"Audience level: {audience_level}.\n"
                f"Lesson plan:\n{plan.model_dump_json(indent=2)}\nWrite the direct-explainer lesson JSON.{feedback}"
            )
            return await self.llm.complete_json(
                LessonPackage,
                EDUCATOR_SYSTEM_PROMPT,
                prompt,
                temperature=0.6,
                max_tokens=2400,
                preprocess=normalize_lesson_payload,
            )

        return self._compose_offline(topic, plan, entry, target_duration_seconds, rng)

    def _compose_offline(
        self,
        topic: str,
        plan: LessonPlan,
        entry: dict[str, object] | None,
        target_duration_seconds: int,
        rng: random.Random,
    ) -> LessonPackage:
        data = entry or GENERIC_AI_ENTRY
        concept = plan.concept
        hook_question = str(data.get("hook_question", f"How does {concept.lower()} actually work?"))
        scene_templates = BEAT_VISUALS.get(concept, BEAT_VISUALS["AI Fundamentals"])
        scene_prompts = [
            normalize_visual_prompt(f"{tpl.format(sensei=SENSEI_CHARACTER_ANCHOR)}, {ANIME_FILM_STYLE}")
            for tpl in scene_templates
        ]

        if target_duration_seconds >= 54:
            layout = [
                (LessonBeatType.HOOK, 0.11),
                (LessonBeatType.EXPLANATION, 0.21),
                (LessonBeatType.EXPLANATION, 0.20),
                (LessonBeatType.EXPLANATION, 0.18),
                (LessonBeatType.EXAMPLE, 0.18),
                (LessonBeatType.TAKEAWAY, 0.12),
            ]
        elif target_duration_seconds >= 38:
            layout = [
                (LessonBeatType.HOOK, 0.12),
                (LessonBeatType.EXPLANATION, 0.24),
                (LessonBeatType.EXPLANATION, 0.24),
                (LessonBeatType.EXAMPLE, 0.24),
                (LessonBeatType.TAKEAWAY, 0.16),
            ]
        else:
            layout = [
                (LessonBeatType.HOOK, 0.17),
                (LessonBeatType.EXPLANATION, 0.37),
                (LessonBeatType.EXAMPLE, 0.27),
                (LessonBeatType.TAKEAWAY, 0.19),
            ]

        steps = plan.diagram_steps
        mechanism_text = "Here is the mechanism: " + ", then ".join(step.lower() for step in steps) + "."
        metaphor_sentence = f"Think of it like {plan.sensei_metaphor}."

        explanation_seen = 0
        beats: list[LessonBeat] = []
        for index, (beat_type, weight) in enumerate(layout):
            budget = target_duration_seconds * weight * WORDS_PER_SECOND
            if beat_type == LessonBeatType.HOOK:
                narration = hook_question
                caption = hook_question[:120]
                label = "AI EXPLAINED"
                visual = scene_prompts[0]
            elif beat_type == LessonBeatType.EXPLANATION and explanation_seen == 0:
                explanation_seen += 1
                extras = [metaphor_sentence] if target_duration_seconds < 38 else []
                narration = self._fit_budget(plan.plain_definition, extras, budget)
                caption = f"{concept} in plain English"[:120]
                label = concept.upper()[:60]
                visual = scene_prompts[1]
            elif beat_type == LessonBeatType.EXPLANATION and explanation_seen == 1:
                explanation_seen += 1
                extras = ["Each part works together in one continuous loop."] if target_duration_seconds >= 54 else []
                narration = self._fit_budget(metaphor_sentence, extras, budget)
                caption = "One metaphor to remember"
                label = "SENSEI METAPHOR"
                visual = scene_prompts[2]
            elif beat_type == LessonBeatType.EXPLANATION:
                narration = self._fit_budget(
                    mechanism_text,
                    ["Each step shapes what the model pays attention to next."],
                    budget,
                )
                caption = "How the mechanism works step by step"
                label = " → ".join(steps)[:60]
                visual = scene_prompts[2]
            elif beat_type == LessonBeatType.EXAMPLE:
                narration = self._fit_budget(plan.concrete_example, [], budget)
                caption = f"Real-world example: {concept}"[:120]
                label = "REAL EXAMPLE"
                visual = scene_prompts[3]
            else:
                narration = self._fit_budget(
                    plan.key_takeaway,
                    ["Follow for your next AI lesson."],
                    budget,
                )
                caption = self._shorten(plan.key_takeaway, 10)
                label = "KEY TAKEAWAY"
                visual = scene_prompts[4]

            duration = round(max(2.5, len(narration.split()) / WORDS_PER_SECOND + 0.35), 1)
            beats.append(
                LessonBeat(
                    beat_type=beat_type,
                    narration=narration,
                    caption=caption,
                    visual_prompt=visual,
                    diagram_label=label,
                    duration_seconds=duration,
                )
            )

        title = f"{concept}: Explained in {target_duration_seconds} Seconds"
        backdrop_prompt = (
            f"{scene_prompts[1]}, main action centered in the middle band of the frame, "
            "darker atmospheric negative space in the upper third and lower third for clean typography"
        )

        return LessonPackage(
            topic=topic,
            title=title[:100],
            concept=concept,
            lesson_number=1,
            beats=beats,
            poster_hook=hook_question[:95],
            poster_takeaway=plan.key_takeaway[:140],
            diagram_steps=[step.upper()[:28] for step in steps],
            anime_background_prompt=backdrop_prompt,
            hashtags=["#LearnAI", "#ArtificialIntelligence", "#AIExplained", "#TechTok", "#SenseiAI", "#MachineLearning"],
            is_aigc=True,
        )

    @staticmethod
    def _match_curriculum(topic: str) -> dict[str, object]:
        lowered = topic.lower()
        best: dict[str, object] | None = None
        best_len = 0
        for entry in AI_CURRICULUM:
            for keyword in entry["keywords"]:  # type: ignore[union-attr]
                if keyword in lowered and len(keyword) > best_len:
                    best = entry
                    best_len = len(keyword)
        if best is not None:
            return best

        cleaned = re.sub(
            r"^(what is|what are|explain|how does|how do|teach me|why does|why do)\s+(an?|the)?\s*",
            "",
            topic.strip().rstrip("?.!"),
            flags=re.I,
        ).strip()
        custom = dict(GENERIC_AI_ENTRY)
        custom["concept"] = (cleaned[:60] or "AI Fundamentals").title()
        custom["hook_question"] = f"How does {custom['concept'].lower()} actually work?"
        return custom

    @staticmethod
    def _fit_budget(core: str, extras: list[str], budget: float) -> str:
        text = core
        if len(text.split()) > budget + 4 and budget < 15:
            text = EducatorAgent._shorten(text, max(6, int(budget + 2)))
        current = len(text.split())
        for extra in extras:
            extra_words = len(extra.split())
            if current + extra_words <= budget + 3.0:
                text = f"{text} {extra}"
                current += extra_words
            if current >= budget - 1.5:
                break
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _shorten(text: str, max_words: int) -> str:
        had_period = text.strip().endswith(".")
        clean = text.strip().rstrip(".")
        if len(clean.split()) <= max_words:
            return clean + ("." if had_period else "")
        for sep in (", and ", ", so ", " instead of ", " rather than ", "; ", ", then "):
            if sep in clean:
                head = clean.split(sep, 1)[0]
                if 4 <= len(head.split()) <= max_words + 2:
                    return head + ("." if had_period else "")
        words = clean.split()[:max_words]
        trailing = {"and", "or", "to", "of", "the", "a", "an", "in", "on", "for", "with", "that", "so"}
        while words and words[-1].lower() in trailing:
            words.pop()
        shortened = " ".join(words)
        if shortened.count("'") % 2 == 1:
            shortened = shortened.replace("'", "")
        if shortened.count('"') % 2 == 1:
            shortened = shortened.replace('"', "")
        return shortened + ("." if had_period else "")

    @staticmethod
    def _apply_guardrails(lesson: LessonPackage) -> LessonPackage:
        prompt = lesson.anime_background_prompt
        for required in ("no text", "no watermark", "no border"):
            if required not in prompt.lower():
                prompt = f"{prompt.rstrip('.')}, {required}"
        lesson.anime_background_prompt = prompt
        lesson.poster_hook = lesson.poster_hook.strip()
        lesson.diagram_steps = [step.strip().upper() for step in lesson.diagram_steps]
        return lesson
