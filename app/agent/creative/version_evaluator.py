from datetime import datetime, timezone

from app.agent.creative.critic import DIMENSION_WEIGHTS
from app.agent.creative.models import (
    CreativeEvaluation,
    CreativeOutcome,
    CreativePolicy,
    ScoreDelta,
    VersionComparison,
    VideoAnalysisReport,
)
from app.agent.creative.policy import load_policy
from app.config import Settings, get_settings
from app.schemas import QualityReport

CRITICAL_DIMENSIONS = ("hook_strength", "story_progression", "audio_quality", "visual_variation", "payoff")


class VersionEvaluator:
    def __init__(self, settings: Settings | None = None, policy: CreativePolicy | None = None) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_policy(self.settings.creative_policy_path)

    def compare(
        self,
        base_report: VideoAnalysisReport,
        base_eval: CreativeEvaluation,
        candidate_report: VideoAnalysisReport,
        candidate_eval: CreativeEvaluation,
        candidate_quality: QualityReport | None = None,
    ) -> VersionComparison:
        deltas: list[ScoreDelta] = []
        regressions: list[str] = []
        improvements: list[str] = []

        for dim in DIMENSION_WEIGHTS:
            before = base_eval.dimension_scores.get(dim, 0.0)
            after = candidate_eval.dimension_scores.get(dim, 0.0)
            delta = round(after - before, 2)
            deltas.append(ScoreDelta(dimension=dim, before=before, after=after, delta=delta))
            if delta <= -self.policy.max_dimension_regression:
                regressions.append(f"{dim} dropped by {abs(delta):.2f} ({before:.2f} -> {after:.2f})")
            elif delta < -0.5 and dim in CRITICAL_DIMENSIONS:
                regressions.append(f"Critical dimension {dim} regressed by {abs(delta):.2f} ({before:.2f} -> {after:.2f})")
            elif delta >= 0.5:
                improvements.append(f"{dim} improved by +{delta:.2f} ({before:.2f} -> {after:.2f})")

        base_w_ids = {(w.dimension, w.scene_index) for w in base_eval.weaknesses}
        cand_w_ids = {(w.dimension, w.scene_index) for w in candidate_eval.weaknesses}
        for dim, scene_idx in sorted(base_w_ids - cand_w_ids, key=lambda x: (x[0], x[1] if x[1] is not None else -1)):
            loc = f"scene {scene_idx}" if scene_idx is not None else "global"
            improvements.append(f"Resolved weakness in {dim} ({loc})")
        new_issues = sorted(cand_w_ids - base_w_ids, key=lambda x: (x[0], x[1] if x[1] is not None else -1))
        for dim, scene_idx in new_issues:
            loc = f"scene {scene_idx}" if scene_idx is not None else "global"
            regressions.append(f"New weakness appeared in {dim} ({loc})")

        factual_ok = True
        if "unsupported_claim" in candidate_eval.critical_issues and "unsupported_claim" not in base_eval.critical_issues:
            factual_ok = False
            regressions.append("Factual veto: candidate introduced unsupported claims")
        if candidate_quality is not None and not (candidate_quality.approved or candidate_quality.draft) and "unsupported_claim" not in base_eval.critical_issues:
            factual_ok = False
            regressions.append(f"Factual veto: QualityAgent rejected candidate script ({candidate_quality.issues[:2]})")
        base_unsupported = set(base_eval.factual_integrity.get("unsupported_sentences", []))
        cand_unsupported = set(candidate_eval.factual_integrity.get("unsupported_sentences", []))
        if cand_unsupported - base_unsupported:
            factual_ok = False
            regressions.append(f"Factual veto: {len(cand_unsupported - base_unsupported)} new unsupported statement(s)")

        technical_ok = True
        if (candidate_report.width, candidate_report.height) != (base_report.width, base_report.height):
            technical_ok = False
            regressions.append(
                f"Technical veto: resolution changed {base_report.width}x{base_report.height} -> {candidate_report.width}x{candidate_report.height}"
            )
        if base_report.fps > 0 and candidate_report.fps < base_report.fps * 0.8:
            technical_ok = False
            regressions.append(f"Technical veto: frame rate dropped {base_report.fps} -> {candidate_report.fps}")
        if not base_report.blank_intervals and candidate_report.blank_intervals:
            technical_ok = False
            regressions.append("Technical veto: candidate introduced black/blank intervals")
        if base_report.audio.has_audio_stream and not candidate_report.audio.has_audio_stream:
            technical_ok = False
            regressions.append("Technical veto: candidate lost its audio stream")
        dur_drift = abs(candidate_report.duration_seconds - base_report.duration_seconds) / max(0.1, base_report.duration_seconds)
        if dur_drift > 0.25 and abs(candidate_report.duration_seconds - base_report.duration_seconds) > 5.0:
            technical_ok = False
            regressions.append(
                f"Technical veto: duration drifted by {dur_drift * 100:.1f}% ({base_report.duration_seconds:.1f}s -> {candidate_report.duration_seconds:.1f}s)"
            )

        scene_deltas = self._scene_deltas(base_eval, candidate_eval)
        overall_delta = round(candidate_eval.overall_score - base_eval.overall_score, 2)
        low_confidence = candidate_eval.evidence_confidence < 0.35
        pending_human_gate = candidate_eval.policy_outcome == CreativeOutcome.HUMAN_REVIEW_REQUIRED
        requires_human = low_confidence or pending_human_gate

        accepted = False
        if not factual_ok:
            stop_reason = "rejected_factual_regression"
        elif not technical_ok:
            stop_reason = "rejected_technical_regression"
        elif regressions:
            stop_reason = "rejected_quality_regression"
        elif low_confidence:
            stop_reason = "human_review_required"
        elif overall_delta < self.policy.min_revision_delta and candidate_eval.policy_outcome != CreativeOutcome.APPROVED:
            stop_reason = "insufficient_improvement"
        else:
            accepted = True
            if candidate_eval.policy_outcome == CreativeOutcome.APPROVED:
                stop_reason = "approved_quality_threshold_met"
            elif pending_human_gate:
                stop_reason = "accepted_improvement_pending_human_review"
            else:
                stop_reason = "accepted_improvement"

        summary_parts = [
            f"v{base_eval.version} ({base_eval.overall_score:.2f}) -> v{candidate_eval.version} ({candidate_eval.overall_score:.2f}), delta={overall_delta:+.2f}.",
            f"Decision: {'ACCEPT' if accepted else ('HUMAN_REVIEW' if requires_human else 'REJECT')} ({stop_reason}).",
        ]
        if improvements:
            summary_parts.append("Gains: " + "; ".join(improvements[:3]) + ".")
        if regressions:
            summary_parts.append("Regressions: " + "; ".join(regressions[:3]) + ".")

        return VersionComparison(
            comparison_id=f"cmp-{base_eval.video_id[:16]}-v{base_eval.version}-v{candidate_eval.version}",
            video_id=base_eval.video_id,
            base_version=base_eval.version,
            candidate_version=candidate_eval.version,
            overall_before=base_eval.overall_score,
            overall_after=candidate_eval.overall_score,
            overall_delta=overall_delta,
            dimension_deltas=deltas,
            scene_deltas=scene_deltas,
            improvements=improvements,
            regressions=regressions,
            factual_integrity_preserved=factual_ok,
            technical_integrity_preserved=technical_ok,
            accepted=accepted,
            requires_human_review=requires_human,
            stop_reason=stop_reason,
            summary=" ".join(summary_parts),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _scene_deltas(base_eval: CreativeEvaluation, candidate_eval: CreativeEvaluation) -> list[dict]:
        cand_by_idx = {s.scene_index: s for s in candidate_eval.scene_evaluations}
        rows: list[dict] = []
        for s in base_eval.scene_evaluations:
            c = cand_by_idx.get(s.scene_index)
            if c is None:
                rows.append({"scene_index": s.scene_index, "beat_id": s.beat_id, "before": s.score, "after": None, "delta": None, "status": "removed"})
            else:
                rows.append(
                    {
                        "scene_index": s.scene_index,
                        "beat_id": s.beat_id,
                        "before": s.score,
                        "after": c.score,
                        "delta": round(c.score - s.score, 2),
                        "status": "revised" if c.score != s.score else "unchanged",
                    }
                )
        return rows
