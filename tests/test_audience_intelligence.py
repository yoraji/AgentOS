import unittest
from datetime import datetime, timezone

from app.agent.audience_intelligence import (
    AUDIENCE_WEIGHTS,
    PILLAR_TARGETS,
    AudienceIntelligence,
    classify_pillar,
)
from app.schemas import (
    ContentPillar,
    EvidenceMetrics,
    HookType,
    ResearchBrief,
    ResearchSource,
    TrendSignal,
    VerifiedClaim,
)


def _verified_brief(topic: str, pillar_hint: str = "psychology") -> ResearchBrief:
    url_a = "https://doi.org/10.1037/0033-2909.133.1.65"
    url_b = "https://doi.org/10.3389/fpsyg.2018.00327"
    return ResearchBrief(
        topic=topic,
        title="Procrastination: What the Research Actually Shows",
        summary="Procrastination is a prevalent form of self-regulatory failure. Task aversiveness strongly predicts delay.",
        sources=[
            ResearchSource(url=url_a, title="The nature of procrastination", published="2007-01-01", relevance=0.92),
            ResearchSource(url=url_b, title="Examining procrastination across goal stages", published="2018-01-01", relevance=0.85),
        ],
        verified_claims=[
            VerifiedClaim(
                claim="Strong and consistent predictors of procrastination were task aversiveness and impulsiveness.",
                source_url=url_a,
                evidence="Strong and consistent predictors of procrastination were task aversiveness and impulsiveness.",
            ),
            VerifiedClaim(
                claim="Task aversiveness and impulsiveness predict procrastination across goal stages.",
                source_url=url_b,
                evidence="Task aversiveness and impulsiveness predict procrastination across goal stages.",
            ),
        ],
        limitations=["The findings rely on self-report measures in student samples."],
        audience_relevance="Relevant to students and young professionals building self-discipline.",
        content_angles=["Procrastination as emotion relief"],
        suggested_hook="Why does your brain avoid hard tasks even when you care?",
        confidence=0.92,
        evidence_metrics=EvidenceMetrics(
            sources_retrieved=4,
            sources_verified=2,
            claims_extracted=2,
            limitations_extracted=1,
            corroborated_claims=2,
            statements_checked=5,
            supported_statements=5,
            unsupported_statements=0,
            unsupported_rate=0.0,
        ),
    )


class AudienceIntelligenceTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.config import Settings

        self.ai = AudienceIntelligence(Settings(openai_api_key=None))

    def test_pillar_classification_across_identity(self) -> None:
        self.assertEqual(classify_pillar("Why do we procrastinate on hard tasks?"), ContentPillar.PSYCHOLOGY_DISCIPLINE)
        self.assertEqual(classify_pillar("How AI agents will change coding jobs"), ContentPillar.AI_TECHNOLOGY_FUTURE)
        self.assertEqual(classify_pillar("What happens inside a black hole in space?"), ContentPillar.SCIENCE_DISCOVERIES)
        self.assertAlmostEqual(sum(PILLAR_TARGETS.values()), 1.0)

    def test_scores_are_explainable_and_trend_never_invented(self) -> None:
        topic = "Why do we procrastinate on things that matter?"
        a = self.ai.assess_offline(topic)
        self.assertEqual(a.content_pillar, ContentPillar.PSYCHOLOGY_DISCIPLINE)
        self.assertIsNone(a.trend_relevance)
        self.assertIsNone(a.trend_source)
        self.assertIn("never guessed", a.score_reasons["trend_relevance"])
        for dim in AUDIENCE_WEIGHTS:
            if dim != "trend_relevance":
                self.assertIn(dim, a.score_reasons)
                self.assertGreaterEqual(getattr(a, dim), 0.0)
                self.assertLessEqual(getattr(a, dim), 10.0)
        expected = sum(AUDIENCE_WEIGHTS[k] * getattr(a, k) for k in AUDIENCE_WEIGHTS if k != "trend_relevance") / sum(
            v for k, v in AUDIENCE_WEIGHTS.items() if k != "trend_relevance"
        )
        self.assertAlmostEqual(a.audience_score, round(expected, 2), places=2)
        self.assertFalse(a.is_virality_prediction)

    def test_real_trend_signal_is_used_and_renormalized(self) -> None:
        topic = "Why do we procrastinate on things that matter?"
        baseline = self.ai.assess_offline(topic)
        signal = TrendSignal(
            keyword="procrastination habits",
            source="manual_csv",
            metric="growth_pct",
            value=120.0,
            captured_at=datetime.now(timezone.utc).isoformat(),
        )
        with_trend = self.ai.assess_offline(topic, trend_signals=[signal])
        self.assertIsNotNone(with_trend.trend_relevance)
        self.assertEqual(with_trend.trend_source, "manual_csv")
        self.assertGreater(with_trend.audience_score, baseline.audience_score)
        self.assertGreater(with_trend.confidence, baseline.confidence)

    def test_audience_appeal_never_overrides_weak_evidence(self) -> None:
        topic = "Why do we procrastinate on things that matter?"
        unverified = self.ai.assess_offline(topic)
        self.assertTrue(unverified.evidence_gap)
        self.assertLess(unverified.evidence_score, 6.0)
        self.assertTrue(any("weak verified evidence" in r for r in unverified.risks))

        verified = self.ai.assess_offline(topic, brief=_verified_brief(topic))
        self.assertGreaterEqual(verified.evidence_score, 8.0)
        self.assertFalse(verified.evidence_gap)
        self.assertLess(abs(unverified.audience_score - verified.audience_score), 0.5)

    def test_mental_health_and_overclaim_risks_flagged(self) -> None:
        a = self.ai.assess_offline("Does dopamine detox cure ADHD and anxiety instantly?")
        self.assertTrue(any("Mental-health" in r for r in a.risks))
        self.assertTrue(any("Absolute or sensational" in r for r in a.risks))

    def test_hooks_are_grammatical_across_question_forms(self) -> None:
        cases = [
            "How AI agents will change entry-level jobs",
            "What happens inside a black hole?",
            "How if-then plans beat willpower",
            "Why spaced repetition beats cramming",
            "Can AI agents really reason across multiple images?",
            "How RAG helps AI answer from your own documents",
            "Why AI models forget earlier instructions",
        ]
        for topic in cases:
            a = self.ai.assess_offline(topic)
            self.assertNotIn("What How", a.suggested_hook)
            self.assertNotIn("What Why", a.suggested_hook)
            self.assertNotIn("Why does How", a.suggested_hook)
            self.assertNotIn("Why does Can", a.suggested_hook)
            self.assertNotIn(" I models", a.suggested_hook)
            self.assertNotIn("How helps", a.suggested_hook)
            self.assertLessEqual(len(a.suggested_hook.split()), 15)

    def test_preferred_hook_type_from_feedback(self) -> None:
        a = self.ai.assess_offline("How habits form", preferred_hook=HookType.MYTH_BUSTER)
        self.assertEqual(a.hook_type, HookType.MYTH_BUSTER)
        self.assertIn("wrong", a.suggested_hook.lower())


if __name__ == "__main__":
    unittest.main()
