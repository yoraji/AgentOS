import re

from app.agent.educator_agent import EducatorAgent
from app.agent.llm import LLMClient
from app.agent.prompt_utils import normalize_lesson_payload, normalize_visual_prompt
from app.agent.reference_sources import match_evergreen
from app.config import Settings, get_settings
from app.services.motion.arc import HOOK_MAX_WORDS, HOOK_MIN_WORDS, TARGET_WPM
from app.schemas import (
    AudienceAssessment,
    ContentPillar,
    HookType,
    LessonBeat,
    LessonBeatType,
    LessonPackage,
    QualityReport,
    ResearchBrief,
)

DURATION_LAYOUTS: dict[int, list[tuple[LessonBeatType, float]]] = {
    20: [
        (LessonBeatType.HOOK, 0.14),
        (LessonBeatType.EXPLANATION, 0.32),
        (LessonBeatType.EXAMPLE, 0.30),
        (LessonBeatType.TAKEAWAY, 0.24),
    ],
    30: [
        (LessonBeatType.HOOK, 0.12),
        (LessonBeatType.EXPLANATION, 0.30),
        (LessonBeatType.EXAMPLE, 0.32),
        (LessonBeatType.TAKEAWAY, 0.26),
    ],
    45: [
        (LessonBeatType.HOOK, 0.09),
        (LessonBeatType.EXPLANATION, 0.24),
        (LessonBeatType.EXPLANATION, 0.21),
        (LessonBeatType.EXAMPLE, 0.26),
        (LessonBeatType.TAKEAWAY, 0.20),
    ],
    60: [
        (LessonBeatType.HOOK, 0.08),
        (LessonBeatType.EXPLANATION, 0.20),
        (LessonBeatType.EXPLANATION, 0.18),
        (LessonBeatType.EXAMPLE, 0.18),
        (LessonBeatType.EXAMPLE, 0.20),
        (LessonBeatType.TAKEAWAY, 0.16),
    ],
}

CTA_BY_PILLAR: dict[ContentPillar, str] = {
    ContentPillar.PSYCHOLOGY_DISCIPLINE: "Follow to understand your mind better.",
    ContentPillar.AI_TECHNOLOGY_FUTURE: "Follow for clear lessons on AI and the future.",
    ContentPillar.SCIENCE_DISCOVERIES: "Follow for more strange and wonderful science.",
}

HASHTAGS_BY_PILLAR: dict[ContentPillar, list[str]] = {
    ContentPillar.PSYCHOLOGY_DISCIPLINE: ["#Psychology", "#SelfImprovement", "#Discipline", "#Mindset", "#LearnOnTikTok", "#SenseiAI"],
    ContentPillar.AI_TECHNOLOGY_FUTURE: ["#AI", "#FutureTech", "#LearnAI", "#Technology", "#TechTok", "#SenseiAI"],
    ContentPillar.SCIENCE_DISCOVERIES: ["#Science", "#Discoveries", "#Universe", "#ScienceTok", "#Curiosity", "#SenseiAI"],
}

SCRIPT_SYSTEM_PROMPT = """You are the ScriptAgent for AgentOs, a faceless cinematic anime Sensei TikTok channel.
Editorial identity: "Understand yourself. Discover the future. Become more."
Pillars: psychology_discipline (40% target), ai_technology_future (35% target), science_discoveries (25% target).

You receive a ResearchBrief (verified claims, source URLs, limitations) and an optional AudienceAssessment.
Strict grounding rules:
- Use ONLY facts present in ResearchBrief.verified_claims, limitations, summary, and sources.
- Never invent statistics, dates, study sizes, company names, or capabilities not in the brief.
- Attribute naturally in spoken English: say "A recent study..." or "Researchers found..." for peer-reviewed DOI sources, and "A recent arXiv paper..." ONLY when the source URL contains arxiv.org. Never call psychology or space science "AI research".
- Tell the viewer what was FOUND, in your own plain words. Never copy abstract sentences, never describe what a study set out to do, and never write as the authors ("we show").
- Every sentence must be complete and make sense when heard once.
- Mention at least one real limitation or boundary when the brief provides one, without sounding academic.

Retention rules:
- Opening 3-5 seconds: a sharp, specific hook of 5-12 words that opens a curiosity gap. Vary hook types; no "Did you know?".
- One central idea per video, explained in simple, natural spoken English (CEFR B1-B2), narrated at 140-160 words per minute.
- Emotional arc, in order: curiosity (the hook opens a question) -> context (the core idea in plain words) -> discovery (what the research found) -> escalation (the catch, the stakes, why it matters to the viewer) -> payoff (answer the hook + one practical rule + a natural invitation to follow).
- Captions <= 10 words each; poster_hook 5-11 words; poster_takeaway 8-20 words; diagram_steps 2-4 short uppercase labels.
- Avoid generic motivational clichés ("believe in yourself", "never give up", "unlock your potential", "game changer"), academic jargon, and engagement bait.
- Visual prompts: cinematic anime film stills of the Sensei demonstrating the idea through physical metaphors (10-480 characters max each).
  Every beat becomes its own scene with its own background, so give each visual_prompt a different setting, camera angle and light that shows THAT beat's idea. Never reuse a setting.

Beat structure: one beat per arc stage, in this order, never merged:
1. hook = curiosity (5-12 words). 2. explanation = context. 3. example = discovery (the key finding).
4. example = escalation (the most surprising experiment, twist or catch in the brief; the emotional peak).
5. takeaway = payoff (answer the hook in concrete terms, then a short invitation to follow).
- 20s, 30s, 45s: exactly 5 beats. 60s: 6 beats (split discovery or escalation in two).
- Continuity: every beat after the hook repeats at least one key word from the topic or from the previous beat
  (e.g. keep saying "tickle", not only "self-generated touch"), so a viewer never loses the thread between scenes.
  Introduce a technical term only next to the plain word it explains.

Duration pacing (150 words per minute): 20s: ~50 words. 30s: ~75 words. 45s: ~112 words. 60s: ~150 words.

Return ONLY valid JSON matching the LessonPackage schema with fields:
topic, title, concept, lesson_number, beats[{beat_type, narration, caption, visual_prompt, diagram_label, duration_seconds}],
poster_hook, poster_takeaway, diagram_steps, anime_background_prompt, hashtags, is_aigc,
content_pillar, hook_type, target_duration_seconds, pattern_change_beat.
"""


class ScriptAgent:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)
        self.educator = EducatorAgent(self.settings)

    async def write(
        self,
        brief: ResearchBrief,
        target_duration_seconds: int = 30,
        feedback: QualityReport | None = None,
        previous: LessonPackage | None = None,
        audience: AudienceAssessment | None = None,
    ) -> LessonPackage:
        target_duration_seconds = self._normalize_duration(target_duration_seconds)
        if self.llm.available:
            revision = ""
            if feedback and previous:
                revision = (
                    "\n\nQualityAgent rejected the previous script. Fix these issues:\n"
                    f"{feedback.model_dump_json(indent=2)}\nPrevious script:\n{previous.model_dump_json(indent=2)}"
                )
            audience_block = (
                f"AudienceAssessment:\n{audience.model_dump_json(indent=2)}\n"
                if audience
                else ""
            )
            prompt = (
                f"Target duration: {target_duration_seconds} seconds (~{round(target_duration_seconds * TARGET_WPM / 60)} words).\n"
                f"{audience_block}"
                f"ResearchBrief:\n{brief.model_dump_json(exclude={'evidence_graph'}, indent=2)}{revision}"
            )
            lesson = await self.llm.complete_json(
                LessonPackage,
                SCRIPT_SYSTEM_PROMPT,
                prompt,
                temperature=0.55,
                max_tokens=2600,
                preprocess=normalize_lesson_payload,
            )
            return self._apply_metadata(lesson, brief, target_duration_seconds, audience)

        tighten = bool(
            feedback and any("pacing" in issue.lower() or "hook" in issue.lower() for issue in feedback.issues)
        )
        return self._compose_grounded(brief, target_duration_seconds, tighten=tighten, audience=audience)

    def _compose_grounded(
        self,
        brief: ResearchBrief,
        target_duration_seconds: int,
        tighten: bool = False,
        audience: AudienceAssessment | None = None,
    ) -> LessonPackage:
        pillar = audience.content_pillar if audience else self._infer_pillar(brief)
        hook_type = audience.hook_type if audience else HookType.CURIOSITY_QUESTION
        is_arxiv = any("arxiv.org" in s.url for s in brief.sources)
        evergreen = match_evergreen(brief.topic)

        primary = brief.sources[0]
        short_source = primary.title.split(":")[0].strip()
        concept = self._concept_name(short_source, brief.topic, pillar)
        hook = self._pick_hook(audience, brief)

        if evergreen:
            attribution = evergreen["attribution"]
        elif is_arxiv:
            attribution = f"A new arXiv paper on {self._domain_phrase(brief)} found"
        elif pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            attribution = "Psychology research found"
        elif pillar == ContentPillar.SCIENCE_DISCOVERIES:
            attribution = "Science research shows"
        else:
            attribution = "Recent research found"

        layout = DURATION_LAYOUTS[target_duration_seconds]
        budgets = [target_duration_seconds * w * 2.25 for _, w in layout]
        expl_budget = budgets[1]
        example_budget = next(b for b, (t, _) in zip(budgets, layout) if t == LessonBeatType.EXAMPLE)

        if tighten:
            hook = self.educator._shorten(hook, 9)
        if not hook.endswith(("?", ".", "!")):
            is_direct_question = bool(
                re.match(r"^(why|how|what|when|where|who)\s+(does|do|did|is|are|was|were|can|could|will|would|should)\b", hook.lower())
                or re.match(r"^(can|could|does|do|did|is|are|will|would|should)\s+", hook.lower())
            )
            hook = hook + ("?" if is_direct_question else ".")

        plain_claims = [c for c in brief.verified_claims if self._jargon_count(c.claim) == 0]
        ranked_claims = sorted(
            [c for c in plain_claims if c.kind != "background"] or plain_claims or brief.verified_claims,
            key=lambda c: (self._jargon_count(c.claim), len(c.claim.split())),
        )
        claim_1 = self._speakable_claim(ranked_claims[0].claim, max(9, int(expl_budget - 8)))
        lead = f"{attribution}: "
        explanation = lead + self._lower_first(claim_1)

        metaphor_sentence = self._metaphor_sentence(pillar, brief)
        if target_duration_seconds <= 20:
            metaphor_sentence = self.educator._shorten(metaphor_sentence, 12)
        bridge = self._bridge_sentence(pillar, brief)
        if len(explanation.split()) < expl_budget + 1:
            explanation = self._fit_budget(explanation, [bridge], expl_budget + 3)

        mechanism = ""
        if len(ranked_claims) > 1:
            claim_2 = self._to_third_person(ranked_claims[1].claim)
            mechanism = self._speakable_claim(claim_2, max(8, int(expl_budget - 3)))

        example_from_mechanism = False
        if brief.limitations:
            limitation = self._speakable_claim(brief.limitations[0].lstrip(", "), max(8, int(example_budget - 3)))
            example = f"But there is a catch. {limitation[0].upper() + limitation[1:]}"
            example_caption = "The limit researchers found"
            example_tag = "REAL LIMIT"
            third_step = "KNOWN LIMIT"
        elif mechanism:
            example = f"In practice, {self._lower_first(mechanism)}"
            example_from_mechanism = True
            example_caption = "How it works in practice"
            example_tag = "IN PRACTICE"
            third_step = "REAL CASE"
        else:
            example = self._metaphor_example(pillar, concept)
            example_caption = "What this looks like in real life"
            example_tag = "REAL LIFE"
            third_step = "REAL LIFE"

        takeaway = self._takeaway_for(brief, pillar, tighten, evergreen)
        cta = CTA_BY_PILLAR[pillar]
        takeaway_budget = budgets[-1]
        if evergreen and evergreen.get("short_takeaway") and (
            target_duration_seconds <= 20 or len((takeaway + " " + cta).split()) > takeaway_budget + 4
        ):
            takeaway = str(evergreen["short_takeaway"])
        elif len(takeaway.split()) > takeaway_budget + 2:
            takeaway = self._speakable_claim(takeaway, max(7, int(takeaway_budget)))
        if tighten:
            payoff = takeaway
        elif len((takeaway + " " + cta).split()) <= takeaway_budget + 4:
            payoff = f"{takeaway} {cta}"
        else:
            payoff = f"{takeaway} Follow for the next lesson."

        steps = self._diagram_steps(pillar, is_arxiv, third_step)
        metaphor = self._metaphor_for(brief, pillar)
        sensei = "anime mentor with short black hair, dark charcoal high-collared cloak with crimson inner lining"
        style = "cinematic anime film still, cel-shaded, crimson and amber lighting, 9:16, no text, no watermark"
        scene_prompts = [
            normalize_visual_prompt(f"{sensei} holding a glowing question mark of light in a dark dojo, crimson rim light, {style}"),
            normalize_visual_prompt(f"{sensei} unrolling a glowing scroll of evidence in a dark library, {style}"),
            normalize_visual_prompt(f"{sensei} {metaphor}, {style}"),
            normalize_visual_prompt(f"{sensei} facing a sudden visual shift: {metaphor}, dramatic amber light, {style}"),
            normalize_visual_prompt(f"{sensei} pointing to a glowing seal on the edge of a floating chart, {style}"),
            normalize_visual_prompt(f"{sensei} handing a single glowing page toward the viewer, calm smile, {style}"),
        ]

        explanation_idx = 0
        example_idx = 0
        beats: list[LessonBeat] = []
        pattern_change_beat = 3 if len(layout) >= 5 else 2

        for idx, (beat_type, _) in enumerate(layout):
            budget = budgets[idx]
            if beat_type == LessonBeatType.HOOK:
                narration = hook
                caption = self._fit_words(hook, 9)
                visual = scene_prompts[0]
                label = "THE QUESTION" if pillar != ContentPillar.AI_TECHNOLOGY_FUTURE else "THE BIG QUESTION"
            elif beat_type == LessonBeatType.EXPLANATION:
                explanation_idx += 1
                if explanation_idx == 1:
                    narration = self._fit_budget(explanation, [metaphor_sentence] if target_duration_seconds < 38 else [], budget)
                    caption = "The core idea in plain English"
                    label = "CORE IDEA"
                    visual = scene_prompts[1]
                else:
                    detail = self._abstract_detail(brief, claim_1)
                    extra = [detail] if detail and len((metaphor_sentence + " " + detail).split()) <= budget + 4 else (
                        [bridge] if len((metaphor_sentence + " " + bridge).split()) <= budget + 4 else []
                    )
                    narration = self._fit_budget(metaphor_sentence, extra, budget)
                    caption = "One metaphor to remember"
                    label = "SENSEI METAPHOR"
                    visual = scene_prompts[2]
            elif beat_type == LessonBeatType.EXAMPLE:
                example_idx += 1
                if example_idx == 1:
                    extras = [mechanism] if (mechanism and not example_from_mechanism and len((example + " " + mechanism).split()) <= budget + 3) else []
                    if not extras and len(example.split()) < budget - 2:
                        extras = [bridge]
                    narration = self._fit_budget(example, extras, budget)
                    if len(narration.split()) < budget - 3:
                        narration = self._fit_budget(narration, [self._metaphor_example(pillar, concept)], budget)
                    caption = example_caption
                    label = example_tag
                    visual = scene_prompts[3]
                else:
                    fallback = mechanism or metaphor_sentence
                    if len(fallback.split()) > budget + 2:
                        fallback = self._speakable_claim(fallback, max(6, int(budget)))
                    narration = self._fit_budget(fallback, [self._metaphor_example(pillar, concept)], budget)
                    caption = "Why this matters in practice"
                    label = "WHY IT MATTERS"
                    visual = scene_prompts[4]
            else:
                narration = payoff if len(payoff.split()) <= budget + 4 else self._speakable_claim(payoff, max(7, int(budget + 1)))
                caption = self._fit_words(takeaway, 9)
                label = "KEY TAKEAWAY"
                visual = scene_prompts[5]

            beats.append(
                LessonBeat(
                    beat_type=beat_type,
                    narration=narration,
                    caption=caption,
                    visual_prompt=visual,
                    diagram_label=label,
                    duration_seconds=self._dur(narration),
                )
            )

        total_words = sum(len(b.narration.split()) for b in beats)
        if total_words < target_duration_seconds * 2.25 * 0.86 and len(beats) >= 4:
            stakes = self._viewer_stakes(pillar, brief)
            target_idx = 2 if len(beats) > 4 else 1
            beats[target_idx].narration = f"{beats[target_idx].narration} {stakes}"
            beats[target_idx].duration_seconds = self._dur(beats[target_idx].narration)

        title_suffix = "What the Research Actually Shows" if not is_arxiv else "What New AI Research Actually Shows"
        return LessonPackage(
            topic=brief.topic,
            title=f"{concept}: {title_suffix}"[:100],
            concept=concept,
            lesson_number=1,
            beats=beats,
            poster_hook=hook[:95],
            poster_takeaway=takeaway[:140],
            diagram_steps=steps,
            anime_background_prompt=scene_prompts[1],
            hashtags=HASHTAGS_BY_PILLAR[pillar],
            is_aigc=True,
            content_pillar=pillar,
            hook_type=hook_type,
            target_duration_seconds=target_duration_seconds,
            pattern_change_beat=pattern_change_beat,
        )

    @staticmethod
    def _apply_metadata(
        lesson: LessonPackage,
        brief: ResearchBrief,
        duration: int,
        audience: AudienceAssessment | None,
    ) -> LessonPackage:
        pillar = audience.content_pillar if audience else (lesson.content_pillar or ScriptAgent._infer_pillar(brief))
        return lesson.model_copy(
            update={
                "content_pillar": pillar,
                "hook_type": lesson.hook_type or (audience.hook_type if audience else HookType.CURIOSITY_QUESTION),
                "target_duration_seconds": duration,
                "pattern_change_beat": lesson.pattern_change_beat or (3 if len(lesson.beats) >= 5 else 2),
            }
        )

    @staticmethod
    def _normalize_duration(duration: int) -> int:
        supported = sorted(DURATION_LAYOUTS)
        return min(supported, key=lambda d: (abs(d - duration), d))

    @staticmethod
    def _infer_pillar(brief: ResearchBrief) -> ContentPillar:
        from app.agent.audience_intelligence import classify_pillar

        return classify_pillar(f"{brief.topic} {brief.title} {brief.summary}")

    @staticmethod
    def _domain_phrase(brief: ResearchBrief) -> str:
        low = f"{brief.topic} {brief.summary}".lower()
        if any(k in low for k in ("coding", "code", "software", "vllm")):
            return "AI-generated code and formal verification"
        if any(k in low for k in ("multimodal", "image", "vision")):
            return "multimodal AI agents"
        if "agent" in low:
            return "autonomous AI agents"
        return "large language models"

    @staticmethod
    def _metaphor_sentence(pillar: ContentPillar, brief: ResearchBrief) -> str:
        low = f"{brief.topic} {brief.summary}".lower()
        if "procrastinat" in low:
            return "Think of it like a smoke alarm overreacting to toast: your brain treats discomfort as danger and runs."
        if "habit" in low:
            return "Think of it like a trail through tall grass: each repetition makes the path easier to walk."
        if "time dilation" in low or "relativity" in low:
            return "Think of time like a river that bends near massive stars, so nearby clocks tick slower."
        if pillar == ContentPillar.AI_TECHNOLOGY_FUTURE:
            return "Think of it like an apprentice checking a map: practice reveals where the map is wrong."
        if pillar == ContentPillar.SCIENCE_DISCOVERIES:
            return "Think of it like a clear lens on the night sky: the hidden pattern suddenly appears."
        return "Think of it like training a muscle: repeated signals reshape how the system responds."

    @staticmethod
    def _metaphor_example(pillar: ContentPillar, concept: str) -> str:
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            return "Imagine planning to study after one quick video, and suddenly an hour has vanished."
        if pillar == ContentPillar.SCIENCE_DISCOVERIES:
            return "Imagine trying to see the effect with bare eyes, while instruments measure it with remarkable precision."
        return f"Think of {concept} like a helpful apprentice whose work you still check before trusting the final answer."

    @staticmethod
    def _bridge_sentence(pillar: ContentPillar, brief: ResearchBrief) -> str:
        low = f"{brief.topic} {brief.summary}".lower()
        if "procrastinat" in low:
            return "Think of an unpleasant task like a loud alarm: delaying it brings quick relief."
        if "multimodal" in low or "image" in low:
            return "Think of images as clues: more clues can confuse the search."
        if "coding" in low or "software" in low:
            return "Passing a quick test is not the same as real-world reliability."
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            return "A personal struggle is often a pattern you can learn to work with."
        if pillar == ContentPillar.SCIENCE_DISCOVERIES:
            return "Think of the unknown like uncharted water: every careful measurement maps a little more."
        return "Real capability shows up under messy conditions, not polished demos."

    @staticmethod
    def _takeaway_for(
        brief: ResearchBrief,
        pillar: ContentPillar,
        tighten: bool,
        evergreen: dict | None,
    ) -> str:
        if evergreen:
            return str(evergreen["takeaway"])
        low = f"{brief.topic} {brief.summary}".lower()
        if any(k in low for k in ("coding", "code", "software")):
            return (
                "Don't just test AI code. Add human-architected verification."
                if tighten
                else "If you use AI to write code, don't stop at tests. Add human-architected verification."
            )
        if any(k in low for k in ("agent", "multimodal", "reasoning")):
            return (
                "Test AI tools yourself before trusting a demo."
                if tighten
                else "Test AI agents on your own tasks, and check the original paper before trusting a demo."
            )
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            return "Start smaller than your motivation wants, and let consistency do the heavy lifting."
        if pillar == ContentPillar.SCIENCE_DISCOVERIES:
            return "The universe rarely follows common sense, and careful experiments reveal what our instincts miss."
        return "Check the original source before trusting a bold claim."

    @staticmethod
    def _diagram_steps(pillar: ContentPillar, is_arxiv: bool, third_step: str) -> list[str]:
        if is_arxiv:
            return ["RESEARCH PAPER", "TESTED CLAIM", third_step]
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            return ["THE TRIGGER", "BRAIN RESPONSE", third_step]
        if pillar == ContentPillar.SCIENCE_DISCOVERIES:
            return ["OBSERVATION", "EXPERIMENT", third_step]
        return ["QUESTION", "EVIDENCE", third_step]

    @staticmethod
    def _concept_name(short_title: str, topic: str, pillar: ContentPillar | None = None) -> str:
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            low = topic.lower()
            for key, name in (
                ("procrastinat", "Procrastination"),
                ("habit", "Habit Formation"),
                ("attention", "Attention Residue"),
                ("willpower", "If-Then Planning"),
                ("spaced", "Spaced Repetition"),
                ("motivation", "Real Motivation"),
            ):
                if key in low:
                    return name
        low = short_title.lower()
        if "vibe-coding" in low and "verified-coding" in low:
            return "Verified Coding"
        if "mi-mmsearch" in low:
            return "MI-MMSearch"
        words = re.findall(r"[A-Za-z0-9-]+", short_title)
        for w in words:
            if w.isupper() and 2 <= len(w) <= 12:
                return w
        stop = {"from", "to", "the", "a", "an", "of", "in", "on", "for", "and", "case", "study"}
        meaningful = [w for w in words if w.lower() not in stop]
        return " ".join(meaningful[:3]).title() if meaningful else "Big Ideas"

    @staticmethod
    def _metaphor_for(brief: ResearchBrief, pillar: ContentPillar | None = None) -> str:
        text = f"{brief.topic} {brief.summary}".lower()
        if "procrastinat" in text:
            return "pushing a heavy stone boulder up a misty mountain staircase one small step at a time"
        if "habit" in text:
            return "carving a glowing path through tall bamboo with a single precise brushstroke"
        if "image" in text or "multimodal" in text or "vision" in text:
            return "holding up three connected picture scrolls that must be read together under one light"
        if any(k in text for k in ("coding", "code", "software")):
            return "forging a glowing sword and inspecting every rune under a magnifying lens before battle"
        if "agent" in text or "search" in text:
            return "guiding an apprentice through a maze of tools while checking each step on a map"
        if pillar == ContentPillar.SCIENCE_DISCOVERIES:
            return "holding a glowing brass astrolabe beneath a sky of swirling stars and bending light"
        return "weighing a glowing claim on a balance scale against a stone tablet of evidence"

    @staticmethod
    def _viewer_stakes(pillar: ContentPillar, brief: ResearchBrief) -> str:
        low = f"{brief.topic} {brief.summary}".lower()
        if "image" in low or "multimodal" in low:
            return "If you use AI tools for visual work, knowing this limit saves hours of frustration."
        if pillar == ContentPillar.AI_TECHNOLOGY_FUTURE:
            return "If you use AI tools for work or study, testing their limits yourself is the smartest habit."
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            return "Imagine blaming yourself for years, when understanding the pattern is what finally sets you free."
        return "Think of moments like this: reality is far stranger and more beautiful than common sense suggests."

    @staticmethod
    def _abstract_detail(brief: ResearchBrief, already_used: str) -> str:
        used_low = already_used.lower()
        for sentence in re.split(r"(?<=[.!?])\s+", brief.summary):
            s = sentence.strip()
            if len(s.split()) < 8 or len(s.split()) > 22:
                continue
            if any(term in s.lower() for term in ("predictors", "results show", "we find", "achieves", "accuracy", "reveals that")):
                if not any(w in used_low for w in s.lower().split()[:5]):
                    return ScriptAgent._to_third_person(s)
        return ""

    @staticmethod
    def _jargon_count(text: str) -> int:
        from app.agent.critic import UNEXPLAINED_JARGON

        low = text.lower()
        return sum(1 for term in UNEXPLAINED_JARGON if term in low)

    @staticmethod
    def _speakable_claim(text: str, max_words: int) -> str:
        clean = re.sub(r"\s+", " ", text.strip())
        clean = re.sub(r"^However,\s+", "", clean, flags=re.I)
        # "In particular, we observe that X" -> "X": the viewer only needs the finding.
        bare = re.sub(
            r"^(?:[^,]{0,40},\s+)?(?:we|results|analyses|data)\s+(?:also\s+)?(?:find|found|observe|observed|show|showed|suggest|indicate)\s+that\s+",
            "", clean, flags=re.I,
        )
        if bare != clean:
            clean = bare[0].upper() + bare[1:]
        for marker in (" reveals that ", " found that ", " shows that ", " showed that ", " suggests that ", " suggest that ", " demonstrated that ", " demonstrate that "):
            if marker in clean.lower() and len(clean.split()) > max_words:
                idx = clean.lower().index(marker) + len(marker)
                tail = clean[idx:].strip()
                if len(tail.split()) >= 6:
                    clean = tail[0].upper() + tail[1:]
                    break
        if clean.endswith(("?", "!")) and len(clean.split()) <= max_words + 3:
            return clean
        if len(clean.split()) <= max_words + 3:
            return clean.rstrip(". ").rstrip(",;:") + "."
        if ": " in clean and len(clean.split()) > max_words + 3:
            head, tail = clean.split(": ", 1)
            reporting = ("found", "show", "shows", "showed", "reveals", "suggests", "suggest", "demonstrates", "demonstrate", "is", "are", "was", "were")
            if head.strip().lower().endswith(reporting) and len(tail.split()) >= 6:
                tail = tail.strip()
                return tail[0].upper() + tail[1:].rstrip(". ").rstrip(",;:") + "."
        for sep in ("; ", ": ", ", which ", ", where ", ", while ", ", and ", ", because "):
            if sep in clean:
                head = clean.split(sep, 1)[0].strip()
                if 8 <= len(head.split()) <= max_words + 3 and not head.lower().endswith(("the", "a", "an", "of", "to", "and", "with")):
                    return head.rstrip(". ").rstrip(",;:") + "."
        return clean.rstrip(". ").rstrip(",;:") + "."  # Too long beats cut off mid-thought.

    @staticmethod
    def _fit_budget(core: str, extras: list[str], budget: float) -> str:
        text = core.strip()
        if not text.endswith((".", "?", "!")):
            text += "."
        if len(text.split()) > budget + 4:
            text = ScriptAgent._speakable_claim(text, max(8, int(budget + 1)))
        current = len(text.split())
        for extra in extras:
            if not extra:
                continue
            extra_words = len(extra.split())
            if current + extra_words <= budget + 2.5:
                text = f"{text} {extra}"
                current += extra_words
            if current >= budget - 1.5:
                break
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _lower_first(text: str) -> str:
        text = text.strip()
        if text.startswith(("I ", "AI ", "A ")) or (len(text) > 1 and text[:2].isupper()):
            return text
        return text[0].lower() + text[1:]

    @staticmethod
    def _to_third_person(text: str) -> str:
        replacements = [
            (r"^However,\s+", ""),
            (r"^To quantify these limitations,\s+we introduce\s+", "To test this, the researchers built "),
            (r"\bwe instantiate\b", "the researchers instantiate"),
            (r"\bwe evaluate\b", "the researchers evaluate"),
            (r"\bwe introduce\b", "the researchers introduce"),
            (r"\bwe propose\b", "the researchers propose"),
            (r"\bwe present\b", "the researchers present"),
            (r"\bwe show\b", "the study shows"),
            (r"\bwe found\b", "the researchers found"),
            (r"\bour benchmark\b", "the benchmark"),
            (r"\bour method\b", "their method"),
            (r"\bour results\b", "the results"),
            (r"\bour tasks\b", "the benchmark tasks"),
        ]
        out = text.strip()
        for pattern, repl in replacements:
            out = re.sub(pattern, repl, out, flags=re.I)
        if out and out[0].islower() and not out.startswith(("arXiv", "e.g.")):
            out = out[0].upper() + out[1:]
        return out

    @classmethod
    def _pick_hook(cls, audience: AudienceAssessment | None, brief: ResearchBrief) -> str:
        """First candidate that fits the 5-12 word hook rule (3-5 seconds at 140-160 words per minute)."""
        candidates = [audience.suggested_hook if audience else "", brief.suggested_hook, brief.topic]
        fitted = [cls._fit_words(c, HOOK_MAX_WORDS) for c in candidates if c and c.strip()]
        return next((h for h in fitted if len(h.split()) >= HOOK_MIN_WORDS), fitted[0] if fitted else brief.topic)

    @staticmethod
    def _fit_words(text: str, max_words: int) -> str:
        words = text.strip().rstrip(".").split()
        if len(words) <= max_words:
            return " ".join(words)
        return " ".join(words[:max_words]).rstrip(",;:") + "."

    @staticmethod
    def _dur(text: str) -> float:
        return round(max(2.0, len(text.split()) / 2.25 + 0.35), 1)
