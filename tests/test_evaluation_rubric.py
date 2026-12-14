import unittest

from pydantic import ValidationError

from app.agent.creative.contracts import (
    CREATIVE_DIMENSIONS,
    SCORE_BANDS,
    EvaluationCriterion,
    EvaluationDimension as D,
    EvaluationProfile,
    EvaluationRubric,
    ObservationKind as K,
)
from app.agent.creative.rubric import (
    DEFAULT_RUBRIC,
    LEGACY_DIMENSION_MAP,
    RUBRIC_VERSION,
    profile_for_pillar,
)
from app.schemas import ContentPillar


class RubricValidationTests(unittest.TestCase):
    def test_default_rubric_covers_all_twelve_dimensions_with_anchors(self) -> None:
        self.assertEqual(DEFAULT_RUBRIC.rubric_version, RUBRIC_VERSION)
        self.assertEqual({c.dimension for c in DEFAULT_RUBRIC.criteria}, set(D))
        self.assertEqual(len(D), 12)
        for criterion in DEFAULT_RUBRIC.criteria:
            self.assertEqual(set(criterion.behavioral_anchors), set(SCORE_BANDS))
            self.assertTrue(criterion.required_observation_kinds)

    def test_criterion_rejects_missing_band(self) -> None:
        with self.assertRaises(ValidationError):
            EvaluationCriterion(
                criterion_id="crit_bad",
                dimension=D.PACING,
                title="Pacing",
                description="Temporal structure of the video.",
                weight=0.1,
                behavioral_anchors={"0-2": "Unwatchable dead air", "9-10": "Perfect rhythm"},
                required_observation_kinds=[K.MOTION],
            )

    def test_all_content_profiles_sum_to_one_and_cover_every_dimension(self) -> None:
        self.assertEqual(
            set(DEFAULT_RUBRIC.profiles),
            {"psychology_discipline", "ai_technology_future", "science_discoveries", "general_story"},
        )
        for profile in DEFAULT_RUBRIC.profiles.values():
            self.assertAlmostEqual(sum(profile.dimension_weights.values()), 1.0, places=4)
            self.assertEqual(set(profile.dimension_weights), set(D))

    def test_profile_rejects_unnormalized_weights(self) -> None:
        weights = {d: 1.0 / 12.0 for d in D}
        weights[D.PACING] = 0.5
        with self.assertRaises(ValidationError):
            EvaluationProfile(
                profile_id="bad_profile",
                description="Weights do not sum to one.",
                dimension_weights=weights,
            )

    def test_rubric_rejects_duplicate_dimensions(self) -> None:
        with self.assertRaises(ValidationError):
            EvaluationRubric(
                rubric_id="bad_rubric",
                rubric_version="3.1.0",
                criteria=DEFAULT_RUBRIC.criteria[:-1] + [DEFAULT_RUBRIC.criteria[0]],
                profiles=DEFAULT_RUBRIC.profiles,
            )

    def test_creative_and_factual_scores_are_separated(self) -> None:
        scores = {d: 8.0 for d in CREATIVE_DIMENSIONS}
        scores[D.FACTUAL_RELIABILITY] = 0.0
        creative = DEFAULT_RUBRIC.creative_score("psychology_discipline", scores)
        factual = DEFAULT_RUBRIC.factual_score(scores)
        self.assertEqual(creative, 8.0)
        self.assertEqual(factual, 0.0)

    def test_creative_score_renormalizes_when_optional_signal_missing(self) -> None:
        scores = {d: 8.0 for d in CREATIVE_DIMENSIONS}
        scores[D.VISUAL_RELEVANCE] = None
        self.assertEqual(DEFAULT_RUBRIC.creative_score("ai_technology_future", scores), 8.0)
        self.assertIsNone(DEFAULT_RUBRIC.creative_score("ai_technology_future", {}))

    def test_profile_for_pillar_mapping(self) -> None:
        for pillar in ContentPillar:
            self.assertEqual(profile_for_pillar(pillar).profile_id, pillar.value)
        self.assertEqual(profile_for_pillar(None).profile_id, "general_story")

    def test_legacy_dimension_map_targets_valid_dimensions(self) -> None:
        for legacy, mapped in LEGACY_DIMENSION_MAP.items():
            self.assertTrue(legacy)
            for dim in mapped:
                self.assertIn(dim, set(D))


if __name__ == "__main__":
    unittest.main()
