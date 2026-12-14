import unittest
from datetime import datetime, timezone

from app.agent.creative import AudioAnalysis, BlankInterval, CreativeEvaluation, CreativeOutcome, CreativePolicy, VideoAnalysisReport
from app.agent.creative.critic import DIMENSION_WEIGHTS
from app.agent.creative.version_evaluator import VersionEvaluator


def _report(duration: float = 20.0, blanks: list[BlankInterval] | None = None, w: int = 1080, h: int = 1920) -> VideoAnalysisReport:
    return VideoAnalysisReport(
        analysis_id="ana-test",
        video_id="vid",
        video_path="/tmp/final.mp4",
        duration_seconds=duration,
        width=w,
        height=h,
        fps=24.0,
        audio=AudioAnalysis(has_audio_stream=True, narration_status="speech_detected", speech_detected=True),
        blank_intervals=blanks or [],
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _eval(version: int, overall: float, dims: dict[str, float] | None = None, critical: list[str] | None = None, confidence: float = 0.85) -> CreativeEvaluation:
    scores = {d: overall for d in DIMENSION_WEIGHTS}
    if dims:
        scores.update(dims)
    return CreativeEvaluation(
        video_id="vid",
        evaluation_id=f"eval-v{version}",
        version=version,
        overall_score=overall,
        dimension_scores=scores,
        critical_issues=critical or [],
        evidence_confidence=confidence,
        factual_integrity={"unsupported_sentences": ["bad claim"] if "unsupported_claim" in (critical or []) else []},
        evaluation_method="test",
        policy_outcome=CreativeOutcome.APPROVED if overall >= 7.0 and not critical else CreativeOutcome.NEEDS_REVISION,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


class VersionEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = VersionEvaluator(policy=CreativePolicy(min_revision_delta=0.3))

    def test_accepts_meaningful_improvement(self) -> None:
        comp = self.evaluator.compare(_report(), _eval(1, 5.2, {"hook_strength": 3.0}), _report(), _eval(2, 7.4, {"hook_strength": 7.8}))
        self.assertTrue(comp.accepted)
        self.assertGreater(comp.overall_delta, 2.0)
        self.assertFalse(comp.requires_human_review)

    def test_vetoes_factual_regression_even_when_score_rises(self) -> None:
        comp = self.evaluator.compare(_report(), _eval(1, 5.0), _report(), _eval(2, 8.5, critical=["unsupported_claim"]))
        self.assertFalse(comp.accepted)
        self.assertFalse(comp.factual_integrity_preserved)
        self.assertEqual(comp.stop_reason, "rejected_factual_regression")

    def test_vetoes_technical_regression(self) -> None:
        comp = self.evaluator.compare(
            _report(),
            _eval(1, 5.0),
            _report(blanks=[BlankInterval(start_seconds=0.0, end_seconds=1.0, duration_seconds=1.0, kind="black")]),
            _eval(2, 8.5),
        )
        self.assertFalse(comp.accepted)
        self.assertFalse(comp.technical_integrity_preserved)
        self.assertEqual(comp.stop_reason, "rejected_technical_regression")

    def test_rejects_insufficient_improvement(self) -> None:
        comp = self.evaluator.compare(_report(), _eval(1, 5.0), _report(), _eval(2, 5.1))
        self.assertFalse(comp.accepted)
        self.assertEqual(comp.stop_reason, "insufficient_improvement")

    def test_low_evidence_confidence_requires_human_review(self) -> None:
        comp = self.evaluator.compare(_report(), _eval(1, 5.0), _report(), _eval(2, 8.0, confidence=0.2))
        self.assertFalse(comp.accepted)
        self.assertTrue(comp.requires_human_review)
        self.assertEqual(comp.stop_reason, "human_review_required")


if __name__ == "__main__":
    unittest.main()
