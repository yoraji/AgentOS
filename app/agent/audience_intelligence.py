import re
from typing import Any

from app.agent.llm import LLMClient
from app.config import Settings, get_settings
from app.schemas import (
    AudienceAssessment,
    ContentPillar,
    EvidenceMetrics,
    HookType,
    ResearchBrief,
    TrendSignal,
)

EDITORIAL_IDENTITY = "Understand yourself. Discover the future. Become more."

PILLAR_TARGETS: dict[ContentPillar, float] = {
    ContentPillar.PSYCHOLOGY_DISCIPLINE: 0.40,
    ContentPillar.AI_TECHNOLOGY_FUTURE: 0.35,
    ContentPillar.SCIENCE_DISCOVERIES: 0.25,
}

AUDIENCE_WEIGHTS: dict[str, float] = {
    "curiosity_potential": 0.22,
    "audience_relevance": 0.20,
    "emotional_appeal": 0.14,
    "practical_value": 0.16,
    "shareability_potential": 0.16,
    "accessibility": 0.12,
    "trend_relevance": 0.12,
}

PILLAR_LEXICON: dict[ContentPillar, tuple[str, ...]] = {
    ContentPillar.PSYCHOLOGY_DISCIPLINE: (
        "habit", "procrastinat", "discipline", "motivat", "focus", "dopamine", "mindset",
        "psycholog", "brain", "emotion", "anxiety", "confidence", "willpower", "routine",
        "sleep", "stress", "memory", "learn", "attention", "distraction", "grit", "resilien",
        "self-improvement", "self improvement", "behavior", "behaviour", "cognitive", "impostor",
    ),
    ContentPillar.AI_TECHNOLOGY_FUTURE: (
        "ai", "artificial intelligence", "llm", "agent", "robot", "algorithm", "coding",
        "software", "model", "machine learning", "neural", "tech", "future", "automation",
        "prompt", "token", "context window", "hallucinat", "quantum comput", "chip", "semiconductor",
        "vr", "ar ", "biotech", "interface", "digital",
    ),
    ContentPillar.SCIENCE_DISCOVERIES: (
        "space", "nasa", "star", "planet", "galaxy", "universe", "cosmos", "black hole",
        "physics", "quantum", "atom", "particle", "biology", "cell", "gene", "dna", "evolution",
        "ocean", "deep sea", "animal", "plant", "climate", "earth", "fossil", "dinosaur",
        "discover", "scientist", "experiment", "telescope", "light", "gravity", "time",
    ),
}

CURIOSITY_CUES = (
    "why", "how", "what if", "actually", "really", "secret", "hidden", "myth", "wrong",
    "surprising", "unexpected", "paradox", "until", "behind", "truth", "fail", "limit",
    "nobody", "never", "before you", "the reason", "what happens", "can ",
)

RELEVANCE_CUES = (
    "you", "your", "habit", "procrastinat", "focus", "study", "work", "career", "job",
    "money", "sleep", "confidence", "anxiety", "stress", "learn", "memory", "phone",
    "social media", "future", "skill", "daily", "everyday", "student", "productivity",
    "relationship", "motivation", "discipline", "decision", "choose", "life",
)

EMOTIONAL_CUES = (
    "awe", "wonder", "universe", "impossible", "breakthrough", "dream", "hope", "fear",
    "stuck", "lost", "power", "transform", "become", "freedom", "control", "overcome",
    "discovery", "first time", "mystery", "beauty", "invisible", "extraordinary", "courage",
)

PRACTICAL_CUES = (
    "how to", "steps", "rule", "technique", "method", "practice", "tip", "hack", "framework",
    "exercise", "protocol", "habit", "routine", "apply", "use", "avoid", "stop", "start",
    "improve", "build", "train", "prompt", "check", "test", "tool", "strategy",
)

SHAREABILITY_CUES = (
    "most people", "everyone", "nobody", "share", "friend", "send this", "if you",
    "people who", "type of person", "surprising", "mind-blowing", "actually", "myth",
    "research shows", "scientists found", "future", "prediction", "warning", "mistake",
)

JARGON_TERMS = (
    "epistemological", "ontological", "phenomenological", "neurotransmitter modulation",
    "prefrontal cortical", "ablation", "gradient descent", "backpropagation", "stochastic",
    "autoregressive", "benchmark", "multimodal", "latent space", "regularization",
    "thermodynamic", "electromagnetic", "photosynthesis", "mitochondrial", "longitudinal",
    "meta-analysis", "statistically significant", "correlation", "causation",
)

OVERCLAIM_CUES = (
    "always", "never fails", "guaranteed", "cure", "100%", "instantly", "everyone should",
    "scientists proved", "proven to", "will make you", "effortless", "secret trick",
)

AUDIENCE_SYSTEM_PROMPT = """You are the Audience Intelligence evaluator for AgentOs, a faceless cinematic anime TikTok channel.
Editorial identity: "Understand yourself. Discover the future. Become more."
Pillars: psychology_discipline (40% target), ai_technology_future (35% target), science_discoveries (25% target).
Evaluate the topic for a general English-speaking TikTok audience (ages 16-34).
Score each audience dimension 0-10 honestly: curiosity_potential, audience_relevance, emotional_appeal,
practical_value, shareability_potential, accessibility.
Do NOT score trend_relevance unless real trend signals are supplied (otherwise null).
Do NOT inflate scores: an AI score is an editorial hypothesis, not a virality prediction.
Suggest a fresh, specific hook (max 14 words, no clickbait lies) and hook_type.
Return ONLY valid JSON with fields:
topic, content_pillar, target_audience, audience_problem, emotional_angle, suggested_hook, hook_type,
curiosity_potential, audience_relevance, emotional_appeal, practical_value, shareability_potential,
accessibility, trend_relevance, score_reasons (object mapping each dimension to a short reason),
risks (list of misleading interpretations or sensitivity risks), recommended_duration_seconds (20, 30, 45, or 60).
"""


def _mentions(keyword: str, text: str) -> bool:
    """Match from the start of a word. Short keywords must be whole words: 'ai' is not in 'daily', nor 'space' in 'spaced'."""
    ending = r"s?\b" if len(keyword.strip()) <= 5 else ""
    return re.search(rf"\b{re.escape(keyword.strip())}{ending}", text) is not None


def classify_pillar(text: str, hint: ContentPillar | None = None) -> ContentPillar:
    if hint is not None:
        return hint
    low = text.lower()
    scores = {
        pillar: sum(1 for kw in keywords if _mentions(kw, low))
        for pillar, keywords in PILLAR_LEXICON.items()
    }
    best = max(scores, key=lambda p: scores[p])
    if scores[best] > 0:
        return best
    if "?" in text and any(w in low for w in ("feel", "think", "want", "afraid", "lazy", "tired")):
        return ContentPillar.PSYCHOLOGY_DISCIPLINE
    return ContentPillar.SCIENCE_DISCOVERIES  # Unknown topics need scholarly sources, not AI preprints.


def _clamp(value: float) -> float:
    return round(max(0.0, min(10.0, value)), 2)


def _hits(text: str, cues: tuple[str, ...]) -> list[str]:
    low = text.lower()
    return [cue for cue in cues if cue in low]


def compute_evidence_score(
    brief: ResearchBrief | None,
    metrics: EvidenceMetrics | None = None,
) -> tuple[float, list[str], list[str]]:
    if brief is None:
        return 2.0, ["No ResearchBrief supplied yet; topic is an unverified idea."], [
            "Unverified topic: run Research Agent before scripting so claims are grounded."
        ]

    em = metrics or brief.evidence_metrics
    verified = em.sources_verified if em else len(brief.sources)
    retrieved = em.sources_retrieved if em else len(brief.sources)
    claims = em.claims_extracted if em else len(brief.verified_claims)
    corroborated = em.corroborated_claims if em else 0
    unsupported_rate = em.unsupported_rate if em else 0.0

    score = 1.5
    reasons: list[str] = []
    risks: list[str] = []

    # Papers by one team, or papers that do not answer the topic, are not independent support. 0 = not measured.
    if em and em.independent_sources:
        verified = min(verified, em.independent_sources)
    if verified >= 2:
        score += 2.6
        reasons.append(f"{verified} sources verified.")
    elif verified == 1:
        score += 1.8
        reasons.append("1 primary source verified; cross-checking with a second source would strengthen it.")
    else:
        reasons.append("Sources listed but not yet verified.")

    if claims >= 3:
        score += 1.4
    elif claims >= 1:
        score += 0.9
    reasons.append(f"{claims} verifiable claim(s) extracted from {retrieved} retrieved candidate(s).")

    if corroborated > 0:
        score += 1.6
        reasons.append(f"{corroborated} claim(s) corroborated across distinct sources.")

    if brief.limitations:
        score += 1.0
        reasons.append("Source limitations are explicitly documented.")
    else:
        risks.append("No limitations recorded; avoid presenting early findings as settled fact.")

    if em is not None and em.statements_checked > 0:
        if unsupported_rate == 0.0:
            score += 2.0
            reasons.append("All checked script statements are supported by the Evidence Graph.")
        elif unsupported_rate > 0.2:
            score -= 2.0
            risks.append(f"{unsupported_rate:.0%} of checked statements lacked support.")
        else:
            score += 0.8

    non_paper = all(
        "arxiv.org" not in src.url for src in brief.sources
    )
    if non_paper and verified >= 1:
        reasons.append("Grounded in non-arXiv reference material (established knowledge / publication).")

    if brief.confidence < 0.65:
        risks.append("Low research confidence; qualify claims with 'early research suggests' or 'may'.")

    return _clamp(score), reasons, risks


def _stem_tokens(text: str) -> set[str]:
    stems: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) <= 2:
            continue
        stems.add(tok[:7] if len(tok) >= 7 else tok)
    return stems


def select_trend_signal(topic: str, signals: list[TrendSignal] | None) -> TrendSignal | None:
    if not signals:
        return None
    topic_tokens = _stem_tokens(topic)
    best: TrendSignal | None = None
    best_overlap = 0
    for sig in signals:
        if not sig.source or not sig.captured_at:
            continue
        sig_tokens = _stem_tokens(sig.keyword)
        overlap = len(topic_tokens & sig_tokens)
        if overlap > best_overlap or (overlap > 0 and best is None):
            best = sig
            best_overlap = overlap
    return best


class AudienceIntelligence:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)

    async def assess(
        self,
        topic: str,
        brief: ResearchBrief | None = None,
        trend_signals: list[TrendSignal] | None = None,
        pillar_hint: ContentPillar | None = None,
        preferred_hook: HookType | None = None,
    ) -> AudienceAssessment:
        if self.llm.available:
            try:
                return await self._assess_llm(topic, brief, trend_signals, pillar_hint, preferred_hook)
            except Exception as exc:
                self.llm.offline_fallback("AudienceIntelligence", exc)
        return self.assess_offline(topic, brief, trend_signals, pillar_hint, preferred_hook)

    async def _assess_llm(
        self,
        topic: str,
        brief: ResearchBrief | None,
        trend_signals: list[TrendSignal] | None,
        pillar_hint: ContentPillar | None,
        preferred_hook: HookType | None,
    ) -> AudienceAssessment:
        trend = select_trend_signal(topic, trend_signals)
        evidence_score, ev_reasons, ev_risks = compute_evidence_score(brief)
        payload: dict[str, Any] = {
            "topic": topic,
            "editorial_identity": EDITORIAL_IDENTITY,
            "pillar_hint": pillar_hint.value if pillar_hint else None,
            "preferred_hook_type": preferred_hook.value if preferred_hook else None,
            "verified_brief": brief.model_dump(exclude={"evidence_graph"}) if brief else None,
            "real_trend_signal": trend.model_dump() if trend else None,
        }
        draft = await self.llm.complete_json(
            AudienceAssessment,
            AUDIENCE_SYSTEM_PROMPT,
            f"Assess this topic:\n{payload}",
            temperature=0.35,
            max_tokens=1200,
            # Recomputed below; a model answering on a 0-10 scale must not fail the whole run.
            preprocess=lambda d: {**d, "confidence": 0.5},
        )
        pillar = pillar_hint or draft.content_pillar
        trend_score = self._trend_score(trend) if trend else None
        audience_score = self._composite_score(draft, trend_score)
        confidence = 0.82 if brief is not None else 0.62
        if trend is not None:
            confidence = min(0.92, confidence + 0.06)
        risks = list(dict.fromkeys(draft.risks + ev_risks + self._safety_risks(topic, draft.suggested_hook)))
        gap = self._has_evidence_gap(audience_score, evidence_score)
        if gap:
            risks.append("High audience potential with weak verified evidence: strengthen research before scripting.")
        reasons = dict(draft.score_reasons)
        reasons["evidence_score"] = " | ".join(ev_reasons)
        reasons["audience_score"] = "Weighted editorial hypothesis (not a virality prediction)."
        if trend is not None:
            reasons["trend_relevance"] = f"Real signal from {trend.source}: {trend.metric}={trend.value}."
        return draft.model_copy(
            update={
                "topic": topic,
                "content_pillar": pillar,
                "trend_relevance": trend_score,
                "trend_source": trend.source if trend else None,
                "evidence_score": evidence_score,
                "audience_score": audience_score,
                "confidence": round(confidence, 2),
                "score_reasons": reasons,
                "risks": risks,
                "evidence_gap": gap,
                "is_virality_prediction": False,
            }
        )

    def assess_offline(
        self,
        topic: str,
        brief: ResearchBrief | None = None,
        trend_signals: list[TrendSignal] | None = None,
        pillar_hint: ContentPillar | None = None,
        preferred_hook: HookType | None = None,
    ) -> AudienceAssessment:
        context = f"{topic} {brief.summary} {brief.title}" if brief else topic
        pillar = classify_pillar(context, pillar_hint)
        trend = select_trend_signal(topic, trend_signals)
        evidence_score, ev_reasons, ev_risks = compute_evidence_score(brief)

        curiosity, c_why = self._score_curiosity(topic, context)
        relevance, r_why = self._score_relevance(topic, context, pillar)
        emotional, e_why = self._score_emotional(context)
        practical, p_why = self._score_practical(topic, context, pillar)
        shareable, s_why = self._score_shareability(context, curiosity, emotional)
        accessibility, a_why = self._score_accessibility(topic, context)
        trend_score = self._trend_score(trend) if trend else None

        hook_type, hook = self._make_hook(topic, pillar, brief, preferred_hook)
        problem, audience, angle = self._audience_profile(pillar, topic, context)
        duration = self._recommend_duration(pillar, practical, accessibility, brief)

        audience_score = self._weighted_score(
            {
                "curiosity_potential": curiosity,
                "audience_relevance": relevance,
                "emotional_appeal": emotional,
                "practical_value": practical,
                "shareability_potential": shareable,
                "accessibility": accessibility,
                "trend_relevance": trend_score,
            }
        )

        confidence = 0.45
        if brief is not None:
            confidence += 0.25
        if trend is not None:
            confidence += 0.10
        if brief is not None and brief.evidence_metrics and brief.evidence_metrics.corroborated_claims > 0:
            confidence += 0.08

        reasons = {
            "curiosity_potential": c_why,
            "audience_relevance": r_why,
            "emotional_appeal": e_why,
            "practical_value": p_why,
            "shareability_potential": s_why,
            "accessibility": a_why,
            "trend_relevance": (
                f"Measured by {trend.source} ({trend.metric}={trend.value})."
                if trend
                else "No reliable trend data supplied; excluded from audience_score (never guessed)."
            ),
            "evidence_score": " | ".join(ev_reasons),
            "audience_score": "Weighted editorial hypothesis across audience dimensions; not a prediction of virality.",
        }

        risks = list(dict.fromkeys(ev_risks + self._safety_risks(topic, hook)))
        gap = self._has_evidence_gap(audience_score, evidence_score)
        if gap:
            risks.append("High audience potential with weak verified evidence: strengthen research before scripting.")

        return AudienceAssessment(
            topic=topic,
            content_pillar=pillar,
            target_audience=audience,
            audience_problem=problem,
            emotional_angle=angle,
            suggested_hook=hook,
            hook_type=hook_type,
            curiosity_potential=curiosity,
            audience_relevance=relevance,
            emotional_appeal=emotional,
            practical_value=practical,
            shareability_potential=shareable,
            accessibility=accessibility,
            trend_relevance=trend_score,
            trend_source=trend.source if trend else None,
            evidence_score=evidence_score,
            audience_score=audience_score,
            confidence=round(min(0.95, confidence), 2),
            score_reasons=reasons,
            risks=risks,
            evidence_gap=gap,
            recommended_duration_seconds=duration,
            is_virality_prediction=False,
        )

    @staticmethod
    def _score_curiosity(topic: str, context: str) -> tuple[float, str]:
        hits = _hits(topic, CURIOSITY_CUES)
        score = 5.1 + 0.95 * len(set(hits))
        if "?" in topic:
            score += 0.7
        if any(w in topic.lower() for w in ("actually", "myth", "wrong", "secret", "hidden", "really", "why", "strange")):
            score += 0.8
        if len(topic.split()) > 22:
            score -= 1.0
        why = f"Information-gap cues: {', '.join(sorted(set(hits))[:5]) or 'none'}; question format={ '?' in topic }."
        return _clamp(score), why

    @staticmethod
    def _score_relevance(topic: str, context: str, pillar: ContentPillar) -> tuple[float, str]:
        hits = _hits(context, RELEVANCE_CUES)
        score = 4.9 + 0.65 * len(set(hits))
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            score += 0.9
        elif pillar == ContentPillar.AI_TECHNOLOGY_FUTURE and any(
            k in context.lower() for k in ("tool", "coding", "work", "job", "agent", "daily", "prompt", "learn")
        ):
            score += 0.7
        elif pillar == ContentPillar.SCIENCE_DISCOVERIES and any(
            k in context.lower() for k in ("brain", "body", "sleep", "earth", "future", "ocean", "time")
        ):
            score += 0.6
        why = f"Everyday-life stakes matched: {', '.join(sorted(set(hits))[:6]) or 'mostly abstract'}."
        return _clamp(score), why

    @staticmethod
    def _score_emotional(context: str) -> tuple[float, str]:
        hits = _hits(context, EMOTIONAL_CUES)
        score = 5.0 + 0.7 * len(set(hits))
        why = f"Emotional triggers: {', '.join(sorted(set(hits))[:5]) or 'neutral tone; needs stronger stakes'}."
        return _clamp(score), why

    @staticmethod
    def _score_practical(topic: str, context: str, pillar: ContentPillar) -> tuple[float, str]:
        hits = _hits(context, PRACTICAL_CUES)
        score = 4.4 + 0.65 * len(set(hits))
        if pillar == ContentPillar.SCIENCE_DISCOVERIES and not hits:
            score = 5.6
        if "how" in topic.lower():
            score += 0.8
        why = f"Actionable cues: {', '.join(sorted(set(hits))[:5]) or 'mainly conceptual/awe value'}."
        return _clamp(score), why

    @staticmethod
    def _score_shareability(context: str, curiosity: float, emotional: float) -> tuple[float, str]:
        hits = _hits(context, SHAREABILITY_CUES)
        score = 4.4 + 0.6 * len(set(hits)) + 0.16 * curiosity + 0.10 * emotional
        why = f"Social-currency / identity cues: {', '.join(sorted(set(hits))[:5]) or 'moderate'}."
        return _clamp(score), why

    @staticmethod
    def _score_accessibility(topic: str, context: str) -> tuple[float, str]:
        jargon = [term for term in JARGON_TERMS if term in context.lower()]
        words = len(topic.split())
        score = 8.6 - 0.9 * len(jargon)
        if words > 16:
            score -= 1.2
        elif words <= 9:
            score += 0.5
        why = (
            f"Dense terms to translate into plain English: {', '.join(jargon[:4])}."
            if jargon
            else "Plain-language topic with no heavy jargon in the core premise."
        )
        return _clamp(score), why

    @staticmethod
    def _trend_score(signal: TrendSignal | None) -> float | None:
        if signal is None:
            return None
        if "growth" in signal.metric.lower() or "pct" in signal.metric.lower():
            return _clamp(5.0 + signal.value / 20.0)
        if "rank" in signal.metric.lower():
            return _clamp(11.0 - signal.value / 10.0)
        return _clamp(5.0 + signal.value / 100.0)

    @staticmethod
    def _weighted_score(dimensions: dict[str, float | None]) -> float:
        active = [(k, v) for k, v in dimensions.items() if v is not None]
        total_weight = sum(AUDIENCE_WEIGHTS[k] for k, _ in active)
        return round(sum(AUDIENCE_WEIGHTS[k] * float(v) for k, v in active) / max(1e-9, total_weight), 2)

    @staticmethod
    def _composite_score(draft: AudienceAssessment, trend_score: float | None) -> float:
        return AudienceIntelligence._weighted_score(
            {
                "curiosity_potential": draft.curiosity_potential,
                "audience_relevance": draft.audience_relevance,
                "emotional_appeal": draft.emotional_appeal,
                "practical_value": draft.practical_value,
                "shareability_potential": draft.shareability_potential,
                "accessibility": draft.accessibility,
                "trend_relevance": trend_score,
            }
        )

    @staticmethod
    def _has_evidence_gap(audience_score: float, evidence_score: float) -> bool:
        return (audience_score >= 7.0 and evidence_score < 6.0) or evidence_score < 4.0

    @staticmethod
    def _safety_risks(topic: str, hook: str) -> list[str]:
        risks: list[str] = []
        low = f"{topic} {hook}".lower()
        if any(cue in low for cue in OVERCLAIM_CUES):
            risks.append("Absolute or sensational wording detected; soften to match what the evidence actually shows.")
        if any(k in low for k in ("depression", "anxiety", "adhd", "trauma", "disorder", "therapy", "dopamine detox")):
            risks.append("Mental-health sensitivity: frame as general education, never diagnosis or medical advice.")
        if any(k in low for k in ("brain", "neuro", "memory", "sleep")):
            risks.append("Avoid pop-neuroscience myths (e.g. 'you only use 10% of your brain' or simplistic left/right brain claims).")
        if any(k in low for k in ("ai ", "agent", "job", "future")):
            risks.append("Avoid deterministic predictions about jobs or AI consciousness; distinguish demonstrated capability from speculation.")
        return risks

    @staticmethod
    def _audience_profile(pillar: ContentPillar, topic: str, context: str) -> tuple[str, str, str]:
        low = context.lower()
        if pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE:
            if any(k in low for k in ("procrastinat", "habit", "discipline", "focus", "distraction", "phone")):
                return (
                    "Wants to be consistent and focused but keeps getting distracted or putting things off.",
                    "Ambitious students and young professionals (16-30) building self-discipline",
                    "Relatable struggle turning into quiet self-mastery and control",
                )
            return (
                "Wants to understand their own thoughts, emotions, and behavior so they can grow with confidence.",
                "Curious self-improvers (16-34) interested in psychology and personal growth",
                "Self-recognition and empowerment: 'this explains me, and I can change it'",
            )
        if pillar == ContentPillar.AI_TECHNOLOGY_FUTURE:
            return (
                "Sees AI and tech changing fast and wants to know what actually matters for their skills and future.",
                "Students, creators, and early-career professionals navigating an AI-driven future",
                "Curiosity about the future paired with practical readiness rather than fear",
            )
        return (
            "Feels everyday life is ordinary and wants to rediscover how strange and amazing reality really is.",
            "Curious general viewers (16-34) who love mind-expanding science and discoveries",
            "Awe and wonder: 'the universe is stranger than I thought'",
        )

    @staticmethod
    def _recommend_duration(
        pillar: ContentPillar,
        practical: float,
        accessibility: float,
        brief: ResearchBrief | None,
    ) -> int:
        if accessibility < 6.0 or (brief and len(brief.verified_claims) >= 4):
            return 45
        if practical >= 7.5 and pillar != ContentPillar.SCIENCE_DISCOVERIES:
            return 45
        if accessibility >= 8.5 and practical < 6.0:
            return 30
        return 30

    @staticmethod
    def _make_hook(
        topic: str,
        pillar: ContentPillar,
        brief: ResearchBrief | None,
        preferred: HookType | None,
    ) -> tuple[HookType, str]:
        clean = re.sub(r"\s+", " ", topic.strip().rstrip("?."))
        low = clean.lower()

        is_direct_question = bool(
            re.match(r"^(why|how|what|when|where|who)\s+(does|do|did|is|are|was|were|can|could|will|would|should|has|have)\b", low)
            or re.match(r"^(can|could|does|do|did|is|are|will|would|should)\s+", low)
        )
        if is_direct_question and preferred not in (HookType.MYTH_BUSTER, HookType.PERSONAL_STAKES):
            return preferred or HookType.CURIOSITY_QUESTION, f"{clean[0].upper() + clean[1:]}?"

        noun = re.sub(
            r"^(what is|what are|what happens inside|what happens when|how does|how do|how can|why does|why do|why is|why are|how|why|what|explain|teach me)\s+(?:(?:an?|the)\s+)?",
            "",
            clean,
            flags=re.I,
        ).strip()
        if not noun:
            noun = clean
        noun = re.sub(r"\s+(is|are)\s+(real|true|possible)$", "", noun, flags=re.I).strip()
        short = " ".join(noun.split()[:9])
        while len(short) > 58 and " " in short:
            short = short.rsplit(" ", 1)[0]
        short = re.sub(r"\b(and|or|of|to|for|with|the|a|an|in|on|by|from)$", "", short, flags=re.I).strip()

        if preferred == HookType.MYTH_BUSTER or (preferred is None and any(k in low for k in ("myth", "wrong", "actually", "dopamine", "multitask"))):
            return HookType.MYTH_BUSTER, f"What does everyone get wrong about {short}?"

        if preferred == HookType.SURPRISING_FACT or (preferred is None and pillar == ContentPillar.SCIENCE_DISCOVERIES):
            if brief and brief.verified_claims:
                claim = brief.verified_claims[0].claim.rstrip(".")
                if len(claim.split()) <= 13:
                    return HookType.SURPRISING_FACT, claim[0].upper() + claim[1:] + ("." if not claim.endswith("?") else "")
            if low.startswith("what happens inside"):
                return HookType.SURPRISING_FACT, f"What really happens inside {short}?"
            if low.startswith("why "):
                return HookType.CURIOSITY_QUESTION, f"{clean[0].upper() + clean[1:]}?"
            return HookType.SURPRISING_FACT, f"What is the strangest thing about {short}?"

        if preferred == HookType.FUTURE_REVEAL or (preferred is None and "future" in low):
            return HookType.FUTURE_REVEAL, f"What {short} means for your future"

        if preferred == HookType.PERSONAL_STAKES or (preferred is None and pillar == ContentPillar.PSYCHOLOGY_DISCIPLINE):
            if "procrastinat" in low:
                return HookType.PERSONAL_STAKES, "Why does your brain avoid hard tasks even when you care?"
            if "habit" in low:
                return HookType.PERSONAL_STAKES, "Why willpower fails where tiny habits win"
            if "focus" in low or "attention" in low:
                return HookType.PERSONAL_STAKES, "What your phone is quietly doing to your focus"
            if "if-then" in low or "willpower" in low:
                return HookType.PERSONAL_STAKES, "Why an if-then plan works better than raw willpower"
            if "motivation" in low or "reward" in low:
                return HookType.PERSONAL_STAKES, "Why rewards can quietly drain your motivation."
            if "neuroplasticity" in low or "rewire" in low:
                return HookType.CURIOSITY_QUESTION, "Can your adult brain really rewire itself?"
            if len(short.split()) > 6:
                return HookType.CURIOSITY_QUESTION, f"Why does { ' '.join(short.split()[:5]) } matter?"
            return HookType.PERSONAL_STAKES, f"What {short} is quietly doing to your mind."

        if brief and brief.suggested_hook:
            return preferred or HookType.CURIOSITY_QUESTION, brief.suggested_hook[:140]
        if "rag" in low or "retrieval" in low:
            return HookType.CURIOSITY_QUESTION, "How can AI answer from your private documents?"
        if "forget" in low or "context window" in low:
            return HookType.CURIOSITY_QUESTION, "Why does AI forget your earlier instructions?"
        if low.startswith("how "):
            rest = clean[4:]
            parts = rest.split(" ", 2)
            if len(parts) == 3 and parts[1].lower().endswith("s") and parts[1].lower() not in ("is", "has", "does"):
                return HookType.CURIOSITY_QUESTION, f"How does {parts[0]} {parts[1][:-1]} {parts[2]}?"
        return HookType.CURIOSITY_QUESTION, f"Why does {short} matter more than you think?"
