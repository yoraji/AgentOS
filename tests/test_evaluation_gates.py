import unittest

from app.agent.creative.contracts import (
    CREATIVE_DIMENSIONS,
    CriticalFailure,
    CriticalFailureCategory,
    EvaluationDecisionState,
    EvaluationDimension as D,
    EvaluationDisagreement,
    EvaluationReport,
    EvaluatorReliabilityReport,
    EvaluatorRunRecord,
    HumanReview,
    ObservationKind as K,
    ObservationSource,
    VerificationAuthority,
    WeaknessSeverity,
)
from app.agent.creative.gates import apply_gate_decision, evaluate_gate
from app.agent.creative.reliability import EvaluatorReliabilityMonitor
from pydantic import ValidationError
from tests.evaluation_helpers import (
    NOW,
    make_factual_failure,
    make_finding,
    make_obs,
    make_report,
    make_technical_failure,
    make_weakness,
)


class GatePolicyTests(unittest.TestCase):
    def test_deterministic_technical_failure_blocks_automatically(self) -> None:
        report = make_report(critical_failures=[make_technical_failure()])
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE)
        self.assertEqual(decision.publish_status, "blocked_by_quality_gate")
        updated = apply_gate_decision(report, decision)
        self.assertEqual(updated.publish_status, "blocked_by_quality_gate")

    def test_evidence_graph_verified_factual_failure_blocks_despite_high_creative_score(self) -> None:
        report = make_report(
            critical_failures=[make_factual_failure()],
            creative_score=9.8,
        )
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE)
        self.assertIn("cf_unsupported_01", decision.blocking_failure_ids)

    def test_single_ai_factual_assertion_requests_verification_instead_of_blocking(self) -> None:
        cf = make_factual_failure(verified_by=VerificationAuthority.AI_ASSERTION, blocks=False)
        report = make_report(critical_failures=[cf])
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.NEEDS_MORE_EVIDENCE)
        self.assertEqual(decision.publish_status, "pending_human_approval")
        self.assertIn(K.FACTUAL_VERIFICATION, decision.requested_observations)

    def test_single_ai_creative_criticism_never_auto_blocks(self) -> None:
        ws = make_weakness(severity=WeaknessSeverity.MAJOR, source=ObservationSource.MODEL)
        findings = [make_finding(f"find_{d.value}", d, 4.0 if d == D.VISUAL_VARIETY else 8.5, weaknesses=[ws] if d == D.VISUAL_VARIETY else []) for d in CREATIVE_DIMENSIONS]
        report = make_report(findings=findings)
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.IMPROVEMENT_REQUIRED)
        self.assertNotEqual(decision.decision_state, EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE)

    def test_contradictory_findings_request_targeted_inspection(self) -> None:
        f1 = make_finding("find_primary", D.PACING, 8.5)
        f2 = make_finding("find_auditor", D.PACING, 4.5)
        dis = EvaluationDisagreement(
            disagreement_id="dis_pacing",
            dimension=D.PACING,
            primary_finding_id="find_primary",
            auditor_finding_id="find_auditor",
            primary_score=8.5,
            auditor_score=4.5,
            kind="score_contradiction",
            severity=WeaknessSeverity.MAJOR,
            observation_ids=["obs_motion_01"],
            requested_observations=[K.SPEECH_TRANSCRIPT],
            resolution="needs_more_evidence",
        )
        report = make_report(findings=[f1], disagreements=[dis])
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.NEEDS_MORE_EVIDENCE)
        self.assertEqual(decision.requested_observations, [K.SPEECH_TRANSCRIPT])

    def test_unresolved_major_disagreement_escalates_to_human_review(self) -> None:
        f1 = make_finding("find_primary", D.STORYTELLING, 8.5)
        f2 = make_finding("find_auditor", D.STORYTELLING, 4.0)
        dis = EvaluationDisagreement(
            disagreement_id="dis_story",
            dimension=D.STORYTELLING,
            primary_finding_id="find_primary",
            auditor_finding_id="find_auditor",
            primary_score=8.5,
            auditor_score=4.0,
            kind="score_contradiction",
            severity=WeaknessSeverity.CRITICAL,
            observation_ids=["obs_motion_01"],
            resolution="unresolved",
        )
        report = make_report(findings=[f1], disagreements=[dis])
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.PENDING_HUMAN_APPROVAL)
        self.assertTrue(decision.requires_human_review)
        self.assertEqual(decision.publish_status, "pending_human_approval")

    def test_low_confidence_major_criticism_requires_human_review(self) -> None:
        ws = make_weakness(severity=WeaknessSeverity.MAJOR)
        f = make_finding(weaknesses=[ws], confidence=0.25)
        findings = [f if x.dimension == D.VISUAL_VARIETY else make_finding(f"find_{x.dimension.value}", x.dimension, 8.5) for x in make_report().findings]
        decision = evaluate_gate(make_report(findings=findings))
        self.assertEqual(decision.decision_state, EvaluationDecisionState.PENDING_HUMAN_APPROVAL)
        self.assertTrue(decision.requires_human_review)

    def test_abstention_and_missing_evidence_request_more_evidence(self) -> None:
        base = make_report().findings
        abstained = make_finding("find_narration", D.NARRATION_QUALITY, score=None)
        findings = [abstained if f.dimension == D.NARRATION_QUALITY else f for f in base]
        decision = evaluate_gate(make_report(findings=findings))
        self.assertEqual(decision.decision_state, EvaluationDecisionState.NEEDS_MORE_EVIDENCE)

        decision2 = evaluate_gate(make_report(missing_evidence=[K.CAPTION_LAYOUT]))
        self.assertEqual(decision2.decision_state, EvaluationDecisionState.NEEDS_MORE_EVIDENCE)
        self.assertEqual(decision2.requested_observations, [K.CAPTION_LAYOUT])

    def test_passing_report_still_requires_human_approval_to_publish(self) -> None:
        report = make_report()
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.EVALUATION_PASSED)
        self.assertEqual(decision.publish_status, "pending_human_approval")
        updated = apply_gate_decision(report, decision)
        self.assertEqual(updated.publish_status, "pending_human_approval")

    def test_unavailable_evaluator_with_no_findings_fails_closed(self) -> None:
        report = make_report(findings=[], available=False)
        decision = evaluate_gate(report)
        self.assertEqual(decision.decision_state, EvaluationDecisionState.EVALUATION_FAILED)


class ReliabilityMonitorTests(unittest.TestCase):
    def _run(self, run_id: str, report_id: str, score: float = 8.0, codes=None, pairwise=None) -> EvaluatorRunRecord:
        return EvaluatorRunRecord(
            run_id=run_id,
            evaluator_id="primary-local",
            model_name="local-heuristic",
            rubric_version="3.1.0",
            item_id="bench_01",
            report_id=report_id,
            scores={d: score for d in D},
            critical_codes=codes or [],
            pairwise_choice=pairwise,
            latency_ms=120.0,
            cost_usd=0.0,
        )

    def test_no_calibration_claim_without_human_labels(self) -> None:
        from app.agent.creative.contracts import BenchmarkCategory, EvaluationBenchmarkItem
        from tests.evaluation_helpers import make_context

        item = EvaluationBenchmarkItem(
            item_id="bench_01",
            title="Unreviewed synthetic clip",
            source_kind="synthetic_controlled",
            categories=[BenchmarkCategory.STATIC_VISUALS],
            context=make_context(),
            expected_critical_codes=["black_opening"],
        )
        monitor = EvaluatorReliabilityMonitor()
        report = make_report()
        result = monitor.evaluate([self._run("run_01", report.report_id, codes=["black_opening"])], {report.report_id: report}, [item])
        self.assertEqual(result.calibration_status, "uncalibrated_no_human_labels")
        self.assertEqual(result.human_reviewed_items, 0)
        self.assertIsNone(result.human_ai_score_agreement)
        self.assertIsNone(result.critical_failure_recall)
        self.assertIsNone(result.false_positives + result.false_negatives if result.human_reviewed_items else None)
        with self.assertRaises(ValidationError):
            EvaluatorReliabilityReport(
                rubric_version="3.1.0",
                total_runs=1,
                human_reviewed_items=0,
                calibration_status="calibrated",
                total_cost_usd=0.0,
                total_latency_ms=1.0,
            )

    def test_metrics_computed_from_completed_human_reviews(self) -> None:
        from app.agent.creative.contracts import BenchmarkCategory, EvaluationBenchmarkItem
        from tests.evaluation_helpers import make_context

        ws = make_weakness("w_01")
        findings = [make_finding(f"find_{d.value}", d, 8.0, weaknesses=[ws] if d == D.VISUAL_VARIETY else []) for d in CREATIVE_DIMENSIONS]
        report = make_report(findings=findings, critical_failures=[make_technical_failure()])
        report = report.model_copy(update={"report_id": "eval_run_2"})
        review = HumanReview(
            review_id="rev_01",
            video_id="vid_test",
            version=1,
            report_id="eval_run_2",
            reviewer_id="human-editor",
            review_status="completed",
            creative_quality_rating=7.5,
            confirmed_weakness_ids=["w_01"],
            confirmed_critical_codes=["black_opening", "missing_narration"],
            approved=False,
            created_at=NOW,
        )
        item = EvaluationBenchmarkItem(
            item_id="bench_01",
            title="Reviewed clip",
            source_kind="agentos_output",
            categories=[BenchmarkCategory.STATIC_VISUALS],
            context=make_context(),
            expected_critical_codes=["black_opening", "missing_narration"],
            human_review=review,
        )
        runs = [
            self._run("run_01", "eval_run_1", score=7.9),
            self._run("run_02", "eval_run_2", score=8.0, codes=["black_opening", "false_alarm"], pairwise="A"),
        ]
        result = EvaluatorReliabilityMonitor().evaluate(
            runs, {"eval_run_2": report}, [item], human_pairwise={"bench_01": "A"}
        )
        self.assertEqual(result.calibration_status, "calibrated")
        self.assertEqual(result.human_reviewed_items, 1)
        self.assertGreater(result.repeated_run_consistency, 0.95)
        self.assertAlmostEqual(result.human_ai_score_agreement, 0.95, places=3)
        self.assertEqual(result.false_positives, 1)
        self.assertEqual(result.false_negatives, 1)
        self.assertEqual(result.critical_failure_recall, 0.5)
        self.assertEqual(result.pairwise_agreement, 1.0)
        self.assertEqual(result.total_latency_ms, 240.0)
        populated = [b for b in result.calibration_bins if b.sample_count > 0]
        self.assertEqual(len(populated), 1)
        self.assertEqual(populated[0].empirical_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
