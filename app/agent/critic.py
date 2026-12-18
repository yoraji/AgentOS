import re

from app.agent.educator_persona import LESSON_CRITIC_SYSTEM_PROMPT
from app.agent.llm import LLMClient
from app.config import Settings, get_settings
from app.schemas import LessonBeatType, LessonCritique, LessonPackage
from app.services.motion.arc import MAX_WPM, MIN_WPM, TARGET_WPM

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)

UNEXPLAINED_JARGON = [
    "stochastic",
    "backpropagation",
    "gradient descent",
    "latent space",
    "autoregressive",
    "self-attention",
    "logits",
    "metacognitive",
    "temporal motivation theory",
    "hyperbolic discounting",
    "gravitational singularity",
    "hilbert space",
]

BANNED_CLICHES = [
    "believe in yourself",
    "never give up",
    "unlock your potential",
    "game changer",
    "game-changer",
    "did you know",
    "smash that",
    "like and subscribe",
    "hustle harder",
    "rise and grind",
    "you got this",
    "everything happens for a reason",
]


class LessonCriticAgent:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)

    async def review(self, lesson: LessonPackage, target_duration_seconds: int) -> LessonCritique:
        heuristic = self._heuristic_review(lesson, target_duration_seconds)
        if not self.llm.available:
            return heuristic

        prompt = (
            f"Target duration: {target_duration_seconds} seconds (ideal total words: {round(target_duration_seconds * TARGET_WPM / 60)}).\n"
            f"Automated pre-check issues: {heuristic.issues or 'none'}\n\n"
            f"Draft lesson JSON:\n{lesson.model_dump_json(indent=2)}"
        )
        try:
            llm_review = await self.llm.complete_json(
                LessonCritique,
                LESSON_CRITIC_SYSTEM_PROMPT,
                prompt,
                temperature=0.2,
                max_tokens=900,
            )
        except Exception as exc:
            self.llm.offline_fallback("Critic", exc)
            return heuristic

        merged_issues = list(dict.fromkeys(heuristic.issues + llm_review.issues))
        merged_notes = list(dict.fromkeys(heuristic.revision_notes + llm_review.revision_notes))
        score = round(min(heuristic.score, llm_review.score), 2)
        approved = llm_review.approved and heuristic.approved and score >= 8.0
        return LessonCritique(
            score=score,
            hook_strength=round(min(heuristic.hook_strength, llm_review.hook_strength), 2),
            clarity_score=round(min(heuristic.clarity_score, llm_review.clarity_score), 2),
            pacing_score=round(min(heuristic.pacing_score, llm_review.pacing_score), 2),
            strengths=list(dict.fromkeys(heuristic.strengths + llm_review.strengths))[:6],
            issues=merged_issues,
            revision_notes=merged_notes,
            approved=approved,
        )

    def _heuristic_review(self, lesson: LessonPackage, target_duration_seconds: int) -> LessonCritique:
        issues: list[str] = []
        notes: list[str] = []
        strengths: list[str] = []

        words = len(lesson.full_narration.split())
        ideal_words = target_duration_seconds * TARGET_WPM / 60  # narration rule: 140-160 words per minute
        word_ratio = words / max(1.0, ideal_words)

        if 0.82 <= word_ratio <= 1.18:
            pacing_score = 9.2
            strengths.append(f"Narration length ({words} words) fits the {target_duration_seconds}s target.")
        elif 0.70 <= word_ratio <= 1.30:
            pacing_score = 7.4
            issues.append(f"Pacing drift: {words} words vs ideal {round(ideal_words)} for {target_duration_seconds}s.")
            notes.append("Adjust narration length to land within 15% of the target speaking time.")
        else:
            pacing_score = 5.0
            issues.append(f"Pacing mismatch: {words} words vs ideal {round(ideal_words)} for {target_duration_seconds}s.")
            notes.append(f"Rewrite beats to match {MIN_WPM}-{MAX_WPM} spoken words per minute.")

        beat_types = [beat.beat_type for beat in lesson.beats]
        required_order = [LessonBeatType.HOOK, LessonBeatType.EXPLANATION, LessonBeatType.EXAMPLE, LessonBeatType.TAKEAWAY]
        if beat_types[0] == LessonBeatType.HOOK and beat_types[-1] == LessonBeatType.TAKEAWAY and all(
            b in beat_types for b in required_order
        ):
            strengths.append("Direct explainer structure: hook -> explanation -> example -> takeaway.")
        else:
            issues.append("Lesson must follow hook -> explanation -> example -> takeaway.")
            notes.append("Remove narrative detours and keep the four direct explainer beats in order.")

        hook_words = len(lesson.beats[0].narration.split())
        hook_text = lesson.beats[0].narration.strip()
        hook_low = hook_text.lower()
        is_question_hook = "?" in hook_text or hook_low.startswith(("why", "how", "what", "can ", "does ", "is "))
        is_declarative_hook = any(
            cue in hook_low
            for cue in ("wrong", "myth", "actually", "real", "brain", "secret", "strange", "truth", "happens", "doing", "avoid")
        )
        if hook_words <= 13 and (is_question_hook or is_declarative_hook):
            hook_strength = 8.9 if hook_words <= 11 else 8.3
            strengths.append("Opening 1-3s hook creates a clear curiosity gap.")
        elif hook_words <= 15:
            hook_strength = 7.6
            issues.append("Hook needs a sharper curiosity gap or surprising stakes (13 words or fewer).")
            notes.append("Open with one specific tension, surprising fact, or question in <= 13 words.")
        else:
            hook_strength = 5.5
            issues.append(f"Hook is too long ({hook_words} words); viewers decide within 1-2 seconds.")
            notes.append("Cut the hook down to a single sharp line of 13 words or fewer.")

        full_lower = lesson.full_narration.lower()
        found_jargon = [term for term in UNEXPLAINED_JARGON if term in full_lower]
        long_captions = [beat.caption for beat in lesson.beats if len(beat.caption.split()) > 12]
        hook_count = len(lesson.poster_hook.split())
        takeaway_count = len(lesson.poster_takeaway.split())
        long_steps = [step for step in lesson.diagram_steps if len(step.split()) > 5]

        clarity_penalty = 0.0
        if found_jargon:
            clarity_penalty += 1.5
            issues.append(f"Unexplained jargon detected: {', '.join(found_jargon)}.")
            notes.append("Replace or immediately define technical jargon in plain English.")
        if long_captions:
            clarity_penalty += 1.0
            issues.append(f"{len(long_captions)} caption(s) exceed 12 words.")
            notes.append("Shorten on-screen captions to 10 words or fewer.")
        if not (4 <= hook_count <= 13):
            clarity_penalty += 0.8
            issues.append(f"poster_hook has {hook_count} words; keep it between 5 and 12.")
            notes.append("Tighten poster_hook to 5-12 words.")
        if not (7 <= takeaway_count <= 24):
            clarity_penalty += 0.8
            issues.append(f"poster_takeaway has {takeaway_count} words; keep it between 8 and 22.")
            notes.append("Tighten poster_takeaway to 8-22 words.")
        if long_steps or not (2 <= len(lesson.diagram_steps) <= 4):
            clarity_penalty += 0.8
            issues.append("diagram_steps must contain 2-4 short labels of 5 words or fewer.")
            notes.append("Shorten diagram_steps so each fits inside a small diagram card.")

        if EMOJI_PATTERN.search(lesson.model_dump_json()) or "#" in lesson.full_narration:
            issues.append("Emojis or inline hashtags found in lesson copy.")
            notes.append("Remove emojis and hashtags from narration and poster text.")

        found_cliches = [c for c in BANNED_CLICHES if c in full_lower]
        if found_cliches:
            clarity_penalty += 1.5
            issues.append(f"Generic motivational cliché or engagement bait detected: {', '.join(found_cliches)}.")
            notes.append("Replace generic clichés with a specific insight and a natural invitation to follow.")

        if clarity_penalty == 0.0:
            strengths.append("Plain-English explanation, short captions, and mobile-ready diagram steps.")
        clarity_score = round(max(4.0, 9.1 - clarity_penalty), 2)

        final_narration = lesson.beats[-1].narration.lower()
        has_payoff_or_cta = any(
            k in final_narration
            for k in ("follow", "remember", "start", "try", "check", "test", "takeaway", "so ", "next time", "small")
        )
        if not has_payoff_or_cta:
            issues.append("Final beat lacks a satisfying payoff or natural call to action.")
            notes.append("End by resolving the opening curiosity gap and giving one clear takeaway or natural follow invitation.")
        elif lesson.target_duration_seconds and lesson.target_duration_seconds >= 45 and not lesson.pattern_change_beat:
            issues.append("Longer videos (45s/60s) should mark a mid-video pattern_change_beat for visual variety.")
            notes.append("Set pattern_change_beat to the beat where the visual metaphor or story angle shifts.")

        prompt_lower = lesson.anime_background_prompt.lower()
        if "no text" not in prompt_lower or "no watermark" not in prompt_lower:
            issues.append("anime_background_prompt must forbid text and watermarks.")
            notes.append("Add 'no text, no letters, no watermark, no border' to anime_background_prompt.")

        score = round(
            0.30 * pacing_score + 0.25 * hook_strength + 0.30 * clarity_score + 0.15 * (9.0 if not issues else 7.0),
            2,
        )
        approved = pacing_score >= 8.0 and hook_strength >= 7.5 and clarity_score >= 8.0 and not issues

        return LessonCritique(
            score=score,
            hook_strength=hook_strength,
            clarity_score=clarity_score,
            pacing_score=pacing_score,
            strengths=strengths,
            issues=issues,
            revision_notes=notes,
            approved=approved,
        )
