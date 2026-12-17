from app.agent.creative.contracts import (
    EvaluationCriterion,
    EvaluationDimension as D,
    EvaluationProfile,
    EvaluationRubric,
    ObservationKind as K,
)
from app.schemas import ContentPillar

RUBRIC_ID = "agentos_tiktok_evaluation"
RUBRIC_VERSION = "3.1.0"

LEGACY_DIMENSION_MAP: dict[str, tuple[D, ...]] = {
    "hook_strength": (D.HOOK_STRENGTH,),
    "first_second_impact": (D.HOOK_STRENGTH,),
    "story_progression": (D.NARRATIVE_COHERENCE, D.STORYTELLING),
    "retention_structure": (D.PACING,),
    "visual_quality": (D.VISUAL_RELEVANCE,),
    "visual_variation": (D.VISUAL_VARIETY,),
    "audio_quality": (D.AUDIO_QUALITY,),
    "narration_quality": (D.NARRATION_QUALITY,),
    "script_quality": (D.STORYTELLING, D.CAPTION_QUALITY),
    "emotional_engagement": (D.EMOTIONAL_ENGAGEMENT,),
    "payoff": (D.ENDING_EFFECTIVENESS,),
}

ANCHORS: dict[D, dict[str, str]] = {
    D.HOOK_STRENGTH: {
        "0-2": "Opens on black/blank frames, a generic greeting, or a cliched bait line with no clear topic or stakes.",
        "3-4": "Topic is identifiable but the opening line is over 15 words, slow to start, or buries the curiosity gap.",
        "5-6": "States a relevant question or claim within 1-3 seconds, but lacks specificity, tension, or visual motion.",
        "7-8": "Opens immediately on a specific curiosity gap, myth, or personal stake in <=13 words with a matching visual.",
        "9-10": "Immediately interrupts scrolling with a sharp, original tension and a visually compelling first second.",
    },
    D.STORYTELLING: {
        "0-2": "Disconnected sentences or random facts with no progression, conflict, example, or resolution.",
        "3-4": "Lists information mechanically; abstract wording or jargon prevents the viewer from following an idea.",
        "5-6": "Clear topic and sequence, but relies on telling rather than showing and offers a thin or generic example.",
        "7-8": "Builds from a concrete hook through a clear explanation and relatable example toward a meaningful insight.",
        "9-10": "Every beat advances a compelling mini-narrative with concrete imagery, escalation, and a memorable payoff.",
    },
    D.NARRATIVE_COHERENCE: {
        "0-2": "Contradictory or incoherent sequence; beats do not connect and the conclusion does not follow.",
        "3-4": "Noticeable logical jumps, repeated points, or a mismatch between the opening promise and body.",
        "5-6": "Mostly logical flow, though transitions between beats are abrupt or one beat restates an earlier point.",
        "7-8": "Each beat builds naturally on the previous one with clear cause-and-effect and no redundant detours.",
        "9-10": "Seamless causal flow where every sentence earns the next and the ending resolves the exact opening question.",
    },
    D.EMOTIONAL_ENGAGEMENT: {
        "0-2": "Flat, clinical, or preachy tone with no human stakes, self-recognition, awe, or emotional texture.",
        "3-4": "Generic motivational phrasing or emotional claims unsupported by concrete human experience.",
        "5-6": "Some relatable stakes or curiosity, but emotional tone stays uniform across the whole video.",
        "7-8": "Creates genuine self-recognition, curiosity, or awe using specific human moments and varied visual tone.",
        "9-10": "Strong emotional resonance aligned with the editorial identity, making the viewer feel understood or inspired.",
    },
    D.VISUAL_RELEVANCE: {
        "0-2": "Visuals are black, blank, unrelated, or contradict the narration throughout the video.",
        "3-4": "Generic decorative backgrounds that ignore the spoken metaphor or show mismatched actions.",
        "5-6": "On-topic imagery that illustrates the general subject but misses key actions or abstract metaphors.",
        "7-8": "Each scene clearly depicts the narration's action or metaphor, helping the viewer grasp abstract ideas.",
        "9-10": "Visuals carry narrative meaning on their own and make complex or invisible concepts instantly intuitive.",
    },
    D.VISUAL_VARIETY: {
        "0-2": "Identical frame or frozen image across nearly the entire video with no visual progression.",
        "3-4": "Repeated compositions, near-duplicate scenes, or long frozen zoom tails that stall visual interest.",
        "5-6": "Distinct scenes exist, but camera work is monotonous or one or more scenes repeat earlier compositions.",
        "7-8": "Distinct compositions and continuous motion across beats with purposeful pattern changes and clean cuts.",
        "9-10": "Deliberate visual rhythm, varied shot scale and movement, and pattern interruptions timed to story turns.",
    },
    D.PACING: {
        "0-2": "Severe dead air, rushed unintelligible delivery, or static stretches that make the video unwatchable.",
        "3-4": "Noticeable dragging (>3s static stretches or silence gaps) or dense, breathless narration.",
        "5-6": "Generally steady pace, but some beats linger after the point lands or transitions dip to black.",
        "7-8": "Consistent forward momentum (~1.8-3.0 spoken words/s), visual changes aligned to ideas, and no dead time.",
        "9-10": "Tight, rhythmic pacing where every second delivers new information or emotion without rushing the viewer.",
    },
    D.NARRATION_QUALITY: {
        "0-2": "No spoken narration where narration is required, or unintelligible/garbled speech.",
        "3-4": "Monotone, mispronounced, poorly paced, or overly academic phrasing that is hard to follow by ear.",
        "5-6": "Intelligible speech with clear words, but some long sentences or slightly unnatural phrasing.",
        "7-8": "Natural, conversational spoken delivery with clear articulation, good emphasis, and plain-English phrasing.",
        "9-10": "Engaging, expressive voice performance whose rhythm and emphasis elevate the script.",
    },
    D.AUDIO_QUALITY: {
        "0-2": "Silent track, missing audio stream, or severe clipping/distortion across most of the video.",
        "3-4": "Very quiet (<-32 dB mean), audible clipping, or long unintended silence gaps.",
        "5-6": "Audible track at acceptable level, but only an ambient pad when speech is expected, or minor level dips.",
        "7-8": "Clean, normalized narration (~-16 LUFS), no clipping, balanced levels, and intentional pauses.",
        "9-10": "Polished broadcast-quality audio with consistent loudness, clean transients, and supportive sound design.",
    },
    D.CAPTION_QUALITY: {
        "0-2": "Missing captions, unreadable contrast, or captions blocked by TikTok UI safe zones.",
        "3-4": "Overlong captions (>12 words), reading speed too fast to finish, or captions out of sync with narration.",
        "5-6": "Readable short captions inside safe zones, but static per-beat text or minor timing drift.",
        "7-8": "Concise, high-contrast captions inside safe zones with comfortable reading time and accurate timing.",
        "9-10": "Crisp, well-timed captions that reinforce key phrases without cluttering the visual focal point.",
    },
    D.ENDING_EFFECTIVENESS: {
        "0-2": "Abrupt cutoff, black ending, or pure engagement bait ('follow for more') with no takeaway.",
        "3-4": "Vague or generic ending that fails to answer the hook or offers only a cliche.",
        "5-6": "Clear closing statement, but the takeaway is predictable or weakly connected to the opening tension.",
        "7-8": "Resolves the opening curiosity gap with one specific, memorable insight before a natural invitation to follow.",
        "9-10": "Satisfying, resonant payoff that reframes the viewer's understanding and invites return viewing.",
    },
    D.FACTUAL_RELIABILITY: {
        "0-2": "Multiple fabricated claims or invented statistics unsupported by the Evidence Graph.",
        "3-4": "At least one material factual claim or number unsupported by the retrieved Evidence Graph.",
        "5-6": "Core claims are supported, but limitations or uncertainty are overstated or framing is misleading.",
        "7-8": "All factual statements and numbers trace to verified Evidence Graph nodes with accurate attribution.",
        "9-10": "Every empirical claim is precisely grounded, cross-checked where possible, and calibrated to source certainty.",
    },
}

REQUIRED_KINDS: dict[D, list[K]] = {
    D.HOOK_STRENGTH: [K.SCENE_BOUNDARY, K.FRAME_SAMPLE],
    D.STORYTELLING: [K.SCENE_BOUNDARY],
    D.NARRATIVE_COHERENCE: [K.SCENE_BOUNDARY],
    D.EMOTIONAL_ENGAGEMENT: [K.FRAME_SAMPLE, K.VISUAL_SEMANTICS],
    D.VISUAL_RELEVANCE: [K.FRAME_SAMPLE, K.VISUAL_SEMANTICS],
    D.VISUAL_VARIETY: [K.MOTION, K.VISUAL_REPETITION],
    D.PACING: [K.MOTION, K.AUDIO_SIGNAL],
    D.NARRATION_QUALITY: [K.AUDIO_SIGNAL, K.SPEECH_TRANSCRIPT],
    D.AUDIO_QUALITY: [K.AUDIO_SIGNAL],
    D.CAPTION_QUALITY: [K.CAPTION_LAYOUT],
    D.ENDING_EFFECTIVENESS: [K.SCENE_BOUNDARY],
    D.FACTUAL_RELIABILITY: [K.FACTUAL_VERIFICATION],
}

DESCRIPTIONS: dict[D, str] = {
    D.HOOK_STRENGTH: "Ability of the first 1-3 seconds (visual + spoken + text) to stop the scroll and establish a clear curiosity gap.",
    D.STORYTELLING: "Strength of the narrative arc, concrete examples, and viewer-centered progression from setup to insight.",
    D.NARRATIVE_COHERENCE: "Logical continuity between beats, absence of repetition, and alignment between the opening promise and conclusion.",
    D.EMOTIONAL_ENGAGEMENT: "Capacity to evoke self-recognition, curiosity, awe, or aspiration consistent with the intended emotional effect.",
    D.VISUAL_RELEVANCE: "Degree to which rendered frames accurately illustrate the spoken narration and intended metaphor.",
    D.VISUAL_VARIETY: "Visual distinctiveness across scenes, continuity of camera motion, and absence of unintended frozen or duplicate frames.",
    D.PACING: "Temporal rhythm of narration, visual changes, transitions, and silences relative to the target duration.",
    D.NARRATION_QUALITY: "Clarity, naturalness, intelligibility, and spoken-language accessibility of the voiceover.",
    D.AUDIO_QUALITY: "Signal quality of the audio track: presence, loudness, clipping, silence gaps, and speech vs. ambient content.",
    D.CAPTION_QUALITY: "Readability, length, safe-zone placement, and synchronization of on-screen text with narration.",
    D.ENDING_EFFECTIVENESS: "How well the final beat resolves the hook, delivers a concrete takeaway, and avoids empty engagement bait.",
    D.FACTUAL_RELIABILITY: "Verification of every factual statement and number against the Evidence Graph and documented limitations.",
}

CRITICAL_GATES = {D.VISUAL_VARIETY, D.AUDIO_QUALITY, D.CAPTION_QUALITY, D.FACTUAL_RELIABILITY}

CRITERIA: list[EvaluationCriterion] = [
    EvaluationCriterion(
        criterion_id=f"crit_{dim.value}",
        dimension=dim,
        title=dim.value.replace("_", " ").title(),
        description=DESCRIPTIONS[dim],
        weight=1.0 / 12.0,
        behavioral_anchors=ANCHORS[dim],
        required_observation_kinds=REQUIRED_KINDS[dim],
        is_critical_gate=dim in CRITICAL_GATES,
    )
    for dim in D
]


def _profile(
    profile_id: str,
    pillar: ContentPillar | None,
    description: str,
    weights: dict[D, float],
    notes: dict[D, str],
) -> EvaluationProfile:
    return EvaluationProfile(
        profile_id=profile_id,
        content_pillar=pillar,
        description=description,
        dimension_weights=weights,
        emphasis_notes=notes,
    )


PROFILES: dict[str, EvaluationProfile] = {
    "psychology_discipline": _profile(
        "psychology_discipline",
        ContentPillar.PSYCHOLOGY_DISCIPLINE,
        "Psychology, behavior, habits, and self-improvement explainers for self-understanding and practical change.",
        {
            D.HOOK_STRENGTH: 0.12,
            D.STORYTELLING: 0.10,
            D.NARRATIVE_COHERENCE: 0.08,
            D.EMOTIONAL_ENGAGEMENT: 0.12,
            D.VISUAL_RELEVANCE: 0.08,
            D.VISUAL_VARIETY: 0.06,
            D.PACING: 0.08,
            D.NARRATION_QUALITY: 0.08,
            D.AUDIO_QUALITY: 0.06,
            D.CAPTION_QUALITY: 0.05,
            D.ENDING_EFFECTIVENESS: 0.07,
            D.FACTUAL_RELIABILITY: 0.10,
        },
        {
            D.EMOTIONAL_ENGAGEMENT: "Prioritize self-recognition and relatable struggle over abstract clinical description.",
            D.ENDING_EFFECTIVENESS: "Expect one small, concrete, non-clinical action or reframe; never diagnosis or medical advice.",
            D.FACTUAL_RELIABILITY: "Distinguish peer-reviewed findings from pop-neuroscience myths and individual variation.",
        },
    ),
    "ai_technology_future": _profile(
        "ai_technology_future",
        ContentPillar.AI_TECHNOLOGY_FUTURE,
        "AI, computing, and future-technology explainers emphasizing accurate mental models and human potential.",
        {
            D.HOOK_STRENGTH: 0.11,
            D.STORYTELLING: 0.08,
            D.NARRATIVE_COHERENCE: 0.10,
            D.EMOTIONAL_ENGAGEMENT: 0.06,
            D.VISUAL_RELEVANCE: 0.11,
            D.VISUAL_VARIETY: 0.07,
            D.PACING: 0.08,
            D.NARRATION_QUALITY: 0.08,
            D.AUDIO_QUALITY: 0.06,
            D.CAPTION_QUALITY: 0.05,
            D.ENDING_EFFECTIVENESS: 0.06,
            D.FACTUAL_RELIABILITY: 0.14,
        },
        {
            D.VISUAL_RELEVANCE: "Metaphors must clarify invisible mechanisms (tokens, context, retrieval) rather than decorate.",
            D.FACTUAL_RELIABILITY: "Penalize deterministic AGI/job-replacement hype and capability claims beyond the cited paper.",
        },
    ),
    "science_discoveries": _profile(
        "science_discoveries",
        ContentPillar.SCIENCE_DISCOVERIES,
        "Science, space, and curiosity-driven explainers focused on awe, evidence, and human potential.",
        {
            D.HOOK_STRENGTH: 0.12,
            D.STORYTELLING: 0.09,
            D.NARRATIVE_COHERENCE: 0.11,
            D.EMOTIONAL_ENGAGEMENT: 0.08,
            D.VISUAL_RELEVANCE: 0.10,
            D.VISUAL_VARIETY: 0.07,
            D.PACING: 0.07,
            D.NARRATION_QUALITY: 0.08,
            D.AUDIO_QUALITY: 0.06,
            D.CAPTION_QUALITY: 0.05,
            D.ENDING_EFFECTIVENESS: 0.06,
            D.FACTUAL_RELIABILITY: 0.11,
        },
        {
            D.STORYTELLING: "Connect cosmic or microscopic scale back to everyday human intuition.",
            D.FACTUAL_RELIABILITY: "Preserve scientific uncertainty and avoid sensationalizing preliminary results.",
        },
    ),
    "general_story": _profile(
        "general_story",
        None,
        "Narrative-led short videos where character, tension, and resolution carry the primary objective.",
        {
            D.HOOK_STRENGTH: 0.13,
            D.STORYTELLING: 0.14,
            D.NARRATIVE_COHERENCE: 0.10,
            D.EMOTIONAL_ENGAGEMENT: 0.11,
            D.VISUAL_RELEVANCE: 0.08,
            D.VISUAL_VARIETY: 0.08,
            D.PACING: 0.09,
            D.NARRATION_QUALITY: 0.07,
            D.AUDIO_QUALITY: 0.05,
            D.CAPTION_QUALITY: 0.04,
            D.ENDING_EFFECTIVENESS: 0.06,
            D.FACTUAL_RELIABILITY: 0.05,
        },
        {
            D.STORYTELLING: "Fictional or dramatized scenes are permitted; factual_reliability applies to real-world claims only.",
            D.EMOTIONAL_ENGAGEMENT: "Character stakes and emotional payoff take priority over instructional density.",
        },
    ),
}

DEFAULT_RUBRIC = EvaluationRubric(
    rubric_id=RUBRIC_ID,
    rubric_version=RUBRIC_VERSION,
    criteria=CRITERIA,
    profiles=PROFILES,
)


def profile_for_pillar(pillar: ContentPillar | None) -> EvaluationProfile:
    if pillar is not None and pillar.value in PROFILES:
        return PROFILES[pillar.value]
    return PROFILES["general_story"]


def load_rubric() -> EvaluationRubric:
    return DEFAULT_RUBRIC
