import unittest

from pydantic import ValidationError

from app.agent.creative.contracts import (
    EVALUATION_SCHEMA_VERSION,
    BenchmarkCategory,
    CriticalFailure,
    CriticalFailureCategory,
    EvaluationBenchmarkItem,
    EvaluationDecisionState,
    EvaluationDimension as D,
    EvaluationFinding,
    EvaluationInterpretation,
    EvaluationReport,
    EvaluatedWeakness,
    HumanReview,
    ImprovementHypothesis,
    ImprovementPlan,
    ImprovementTask,
    MeasurementMethod as M,
    ObservationKind as K,
    ObservationSource,
    OwnerComponent,
    ProvenanceKind,
    VerificationAuthority,
    VerificationCriterion,
    VerificationOperator,
    WeaknessSeverity,
)
from tests.evaluation_helpers import (
    NOW,
    SHA,
    make_context,
    make_factual_failure,
    make_finding,
    make_interp,
    make_obs,
    make_report,
    make_technical_failure,
    make_weakness,
)


class ProvenanceContractTests(unittest.TestCase):
    def test_observation_defaults_and_schema_version(self) -> None:
        obs = make_obs()
        self.assertEqual(obs.provenance, ProvenanceKind.OBSERVATION)
        self.assertEqual(obs.schema_version, EVALUATION_SCHEMA_VERSION)
        self.assertEqual(obs.source, ObservationSource.DETERMINISTIC)

    def test_model_methods_cannot_masquerade_as_deterministic(self) -> None:
        for method in (M.VLM_FRAME_INSPECTION, M.ASR_TRANSCRIPTION):
            with self.subTest(method=method), self.assertRaises(ValidationError):
                make_obs(source=ObservationSource.DETERMINISTIC, method=method)

    def test_deterministic_methods_cannot_be_tagged_model_or_human(self) -> None:
        for source in (ObservationSource.MODEL, ObservationSource.HUMAN):
            with self.subTest(source=source), self.assertRaises(ValidationError):
                make_obs(source=source, method=M.PILLOW_ROI_DIFF)

    def test_human_observation_requires_human_method(self) -> None:
        with self.assertRaises(ValidationError):
            make_obs(source=ObservationSource.HUMAN, method=M.VLM_FRAME_INSPECTION)
        obs = make_obs(source=ObservationSource.HUMAN, method=M.HUMAN_REVIEW, value="Readable captions")
        self.assertEqual(obs.source, ObservationSource.HUMAN)

    def test_inverted_and_nonfinite_observations_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            make_obs(start=5.0, end=2.0)
        with self.assertRaises(ValidationError):
            make_obs(value=float("nan"))
        with self.assertRaises(ValidationError):
            make_obs(confidence=1.2)

    def test_interpretation_and_hypothesis_require_observation_ids(self) -> None:
        with self.assertRaises(ValidationError):
            EvaluationInterpretation(
                interpretation_id="int_bad",
                dimension=D.HOOK_STRENGTH,
                observation_ids=[],
                statement="Hook is weak.",
                evaluator_id="primary",
                confidence=0.8,
            )
        hyp = ImprovementHypothesis(
            hypothesis_id="hyp_01",
            weakness_id="w_01",
            observation_ids=["obs_motion_01"],
            statement="Extending zoom span across the whole beat may remove the frozen tail.",
            expected_impact=7.5,
            confidence=0.8,
        )
        self.assertEqual(hyp.provenance, ProvenanceKind.HYPOTHESIS)

    def test_extra_fields_forbidden(self) -> None:
        payload = make_obs().model_dump()
        payload["subjective_vibe"] = "cinematic"
        with self.assertRaises(ValidationError):
            type(make_obs()).model_validate(payload)


class FindingAndReportValidationTests(unittest.TestCase):
    def test_score_boundaries(self) -> None:
        self.assertEqual(make_finding(score=0.0).score, 0.0)
        self.assertEqual(make_finding(score=10.0).score, 10.0)
        for bad in (-0.01, 10.01):
            with self.subTest(score=bad), self.assertRaises(ValidationError):
                make_finding(score=bad)

    def test_creative_finding_cannot_be_deterministic(self) -> None:
        with self.assertRaises(ValidationError):
            make_finding(dim=D.EMOTIONAL_ENGAGEMENT, source=ObservationSource.DETERMINISTIC)

    def test_factual_finding_can_be_deterministic(self) -> None:
        finding = make_finding(dim=D.FACTUAL_RELIABILITY, score=10.0, source=ObservationSource.DETERMINISTIC)
        self.assertEqual(finding.score, 10.0)

    def test_non_abstained_finding_requires_evidence_and_explanation(self) -> None:
        with self.assertRaises(ValidationError):
            EvaluationFinding(
                finding_id="find_no_ev",
                dimension=D.PACING,
                score=7.0,
                explanation="Pacing drags in scene 2.",
                observation_ids=[],
                confidence=0.8,
                source=ObservationSource.MODEL,
            )
        with self.assertRaises(ValidationError):
            EvaluationFinding(
                finding_id="find_no_exp",
                dimension=D.PACING,
                score=7.0,
                explanation="",
                observation_ids=["obs_motion_01"],
                confidence=0.8,
                source=ObservationSource.MODEL,
            )

    def test_abstention_rules(self) -> None:
        abstained = make_finding(score=None)
        self.assertTrue(abstained.abstained)
        with self.assertRaises(ValidationError):
            EvaluationFinding(
                finding_id="find_bad_abs",
                dimension=D.NARRATION_QUALITY,
                score=5.0,
                abstained=True,
                abstention_reason="No ASR.",
                confidence=0.0,
                source=ObservationSource.MODEL,
            )
        with self.assertRaises(ValidationError):
            EvaluationFinding(
                finding_id="find_no_reason",
                dimension=D.NARRATION_QUALITY,
                abstained=True,
                confidence=0.0,
                source=ObservationSource.MODEL,
            )

    def test_report_rejects_dangling_observation_references(self) -> None:
        bad = make_finding(obs_ids=["obs_does_not_exist"])
        with self.assertRaises(ValidationError):
            make_report(findings=[bad])

    def test_report_rejects_hallucinated_timestamps(self) -> None:
        with self.assertRaises(ValidationError):
            make_report(observations=[make_obs(start=18.0, end=25.0)])
        with self.assertRaises(ValidationError):
            make_report(observations=[make_obs(start=22.0, end=None)])

    def test_deterministic_weakness_requires_deterministic_observation(self) -> None:
        model_obs = make_obs(
            source=ObservationSource.MODEL,
            method=M.VLM_FRAME_INSPECTION,
            kind=K.VISUAL_SEMANTICS,
            value="Frame looks static",
            confidence=0.7,
        )
        ws = make_weakness(source=ObservationSource.DETERMINISTIC)
        finding = make_finding(weaknesses=[ws])
        with self.assertRaises(ValidationError):
            make_report(findings=[finding], observations=[model_obs])

    def test_blocked_state_requires_verified_auto_blocking_failure(self) -> None:
        with self.assertRaises(ValidationError):
            make_report(decision_state=EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE)
        report = make_report(
            critical_failures=[make_technical_failure()],
            decision_state=EvaluationDecisionState.BLOCKED_BY_QUALITY_GATE,
        )
        self.assertEqual(report.publish_status, "blocked_by_quality_gate")
        with self.assertRaises(ValidationError):
            make_report(
                critical_failures=[make_technical_failure()],
                decision_state=EvaluationDecisionState.EVALUATION_PASSED,
            )

    def test_passed_state_rejects_unresolved_major_disagreement(self) -> None:
        from app.agent.creative.contracts import EvaluationDisagreement

        f1 = make_finding("find_primary", D.PACING, 8.5)
        f2 = make_finding("find_auditor", D.PACING, 4.0)
        dis = EvaluationDisagreement(
            disagreement_id="dis_01",
            dimension=D.PACING,
            primary_finding_id="find_primary",
            auditor_finding_id="find_auditor",
            primary_score=8.5,
            auditor_score=4.0,
            kind="score_contradiction",
            severity=WeaknessSeverity.MAJOR,
            observation_ids=["obs_motion_01"],
        )
        with self.assertRaises(ValidationError):
            make_report(
                findings=[f1],
                disagreements=[dis],
                decision_state=EvaluationDecisionState.EVALUATION_PASSED,
            )


class CriticalFailureAuthorityTests(unittest.TestCase):
    def test_ai_assertion_cannot_auto_block(self) -> None:
        with self.assertRaises(ValidationError):
            make_factual_failure(verified_by=VerificationAuthority.AI_ASSERTION, blocks=True)
        with self.assertRaises(ValidationError):
            CriticalFailure(
                failure_id="cf_tech_ai",
                category=CriticalFailureCategory.TECHNICAL,
                code="blur",
                description="AI thinks video is blurry.",
                observation_ids=["obs_motion_01"],
                verified_by=VerificationAuthority.AI_ASSERTION,
                blocks_automatically=True,
            )

    def test_factual_block_requires_evidence_graph_or_human_and_unsupported_verdict(self) -> None:
        with self.assertRaises(ValidationError):
            make_factual_failure(verified_by=VerificationAuthority.EVIDENCE_GRAPH, supported=True)
        cf = make_factual_failure()
        self.assertTrue(cf.blocks_automatically)


class ImprovementAndBenchmarkContractTests(unittest.TestCase):
    def _task(self, **overrides) -> ImprovementTask:
        hyp = ImprovementHypothesis(
            hypothesis_id="hyp_01",
            weakness_id="w_01",
            observation_ids=["obs_motion_01"],
            statement="Continuous zoom drift should eliminate the static tail.",
            expected_impact=8.0,
            confidence=0.9,
        )
        vc = VerificationCriterion(
            criterion_id="vc_01",
            description="Frozen intervals in scene 0 must be eliminated.",
            observation_kind=K.MOTION,
            metric="frozen_seconds",
            operator=VerificationOperator.LTE,
            threshold=0.0,
            scene_index=0,
        )
        data = {
            "task_id": "task_01",
            "weakness_id": "w_01",
            "problem_description": "Scene 0 freezes for 3 seconds.",
            "observation_ids": ["obs_motion_01"],
            "hypothesis": hyp,
            "severity": WeaknessSeverity.MAJOR,
            "confidence": 0.9,
            "expected_impact": 8.0,
            "estimated_cost_usd": 0.0,
            "estimated_latency_seconds": 12.0,
            "owner_component": OwnerComponent.RENDERER,
            "target_assets": ["segment:scene_00", "video:final"],
            "preserve_assets": ["image:scene_00", "audio:scene_00"],
            "regeneration_scope": "motion_profile",
            "verification_criteria": [vc],
        }
        data.update(overrides)
        return ImprovementTask(**data)

    def test_task_requires_evidence_targets_and_verification(self) -> None:
        task = self._task()
        self.assertGreater(task.priority_score, 0.0)
        for field in ("observation_ids", "target_assets", "verification_criteria"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self._task(**{field: []})

    def test_numeric_verification_operator_rejects_string_threshold(self) -> None:
        with self.assertRaises(ValidationError):
            VerificationCriterion(
                criterion_id="vc_bad",
                description="Invalid string threshold for numeric comparison.",
                observation_kind=K.MOTION,
                metric="frozen_seconds",
                operator=VerificationOperator.LTE,
                threshold="zero",
            )

    def test_plan_validates_versions_and_dependencies(self) -> None:
        task = self._task()
        plan = ImprovementPlan(
            plan_id="plan_01",
            video_id="vid_test",
            base_report_id="eval_test_01",
            base_version=1,
            target_version=2,
            tasks=[task],
            created_at=NOW,
        )
        self.assertEqual(plan.target_version, 2)
        with self.assertRaises(ValidationError):
            ImprovementPlan(
                plan_id="plan_bad",
                video_id="vid_test",
                base_report_id="eval_test_01",
                base_version=2,
                target_version=2,
                tasks=[task],
                created_at=NOW,
            )
        with self.assertRaises(ValidationError):
            ImprovementPlan(
                plan_id="plan_bad_dep",
                video_id="vid_test",
                base_report_id="eval_test_01",
                base_version=1,
                target_version=2,
                tasks=[self._task(depends_on=["task_01"])],
                created_at=NOW,
            )

    def test_pending_human_review_cannot_contain_fabricated_judgments(self) -> None:
        pending = HumanReview(
            review_id="rev_01",
            video_id="vid_test",
            version=1,
            report_id="eval_test_01",
            created_at=NOW,
        )
        self.assertEqual(pending.review_status, "pending")
        with self.assertRaises(ValidationError):
            HumanReview(
                review_id="rev_bad",
                video_id="vid_test",
                version=1,
                report_id="eval_test_01",
                review_status="pending",
                approved=True,
                created_at=NOW,
            )
        with self.assertRaises(ValidationError):
            HumanReview(
                review_id="rev_incomplete",
                video_id="vid_test",
                version=1,
                report_id="eval_test_01",
                review_status="completed",
                created_at=NOW,
            )

    def test_benchmark_covers_all_required_categories_and_intentional_repetition(self) -> None:
        expected = {
            "strong", "weak", "static_visuals", "poor_storytelling", "weak_hook",
            "narration_visual_mismatch", "caption_problems", "audio_problems",
            "unsupported_factual_claims", "intentional_artistic_repetition",
        }
        self.assertEqual({c.value for c in BenchmarkCategory}, expected)
        item = EvaluationBenchmarkItem(
            item_id="bench_artistic_01",
            title="Intentional motif repetition",
            source_kind="synthetic_controlled",
            categories=[BenchmarkCategory.INTENTIONAL_ARTISTIC_REPETITION, BenchmarkCategory.STRONG],
            context=make_context(),
            intentional_artistic_repetition=True,
        )
        self.assertIsNone(item.human_review)
        self.assertTrue(item.intentional_artistic_repetition)


if __name__ == "__main__":
    unittest.main()
