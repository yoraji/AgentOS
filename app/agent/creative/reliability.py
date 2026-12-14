import statistics
from collections import defaultdict

from app.agent.creative.contracts import (
    CREATIVE_DIMENSIONS,
    CalibrationBin,
    EvaluationBenchmarkItem,
    EvaluationDimension,
    EvaluationReport,
    EvaluatorReliabilityReport,
    EvaluatorRunRecord,
)
from app.agent.creative.rubric import RUBRIC_VERSION


class EvaluatorReliabilityMonitor:
    def __init__(self, rubric_version: str = RUBRIC_VERSION) -> None:
        self.rubric_version = rubric_version

    def evaluate(
        self,
        runs: list[EvaluatorRunRecord],
        reports: dict[str, EvaluationReport],
        benchmark_items: list[EvaluationBenchmarkItem],
        human_pairwise: dict[str, str] | None = None,
    ) -> EvaluatorReliabilityReport:
        human_pairwise = human_pairwise or {}
        items_by_id = {item.item_id: item for item in benchmark_items}
        runs_by_item: dict[str, list[EvaluatorRunRecord]] = defaultdict(list)
        for run in runs:
            runs_by_item[run.item_id].append(run)

        consistency = self._repeated_run_consistency(runs)
        reviewed = [
            item for item in benchmark_items
            if item.human_review is not None and item.human_review.review_status == "completed"
        ]

        score_agreements: list[float] = []
        false_positives = 0
        false_negatives = 0
        tp_critical = 0
        fn_critical = 0
        pairwise_matches = 0
        pairwise_total = 0
        confidence_outcomes: list[tuple[float, bool]] = []

        for item in reviewed:
            review = item.human_review
            assert review is not None
            item_runs = sorted(
                (r for r in runs_by_item.get(item.item_id, []) if r.rubric_version == self.rubric_version),
                key=lambda r: r.run_id,
            )
            if not item_runs:
                continue
            latest = item_runs[-1]
            report = reports.get(latest.report_id)

            ai_creative = report.track_scores.creative_quality if report else self._mean_creative(latest.scores)
            if ai_creative is not None and review.creative_quality_rating is not None:
                score_agreements.append(1.0 - abs(ai_creative - review.creative_quality_rating) / 10.0)

            human_critical = set(review.confirmed_critical_codes)
            ai_codes = set(latest.critical_codes)
            tp_codes = human_critical & ai_codes
            fp_codes = ai_codes - human_critical
            fn_codes = human_critical - ai_codes
            false_positives += len(fp_codes)
            false_negatives += len(fn_codes)
            if human_critical:
                tp_critical += len(tp_codes)
                fn_critical += len(fn_codes)

            if latest.pairwise_choice is not None and item.item_id in human_pairwise:
                pairwise_total += 1
                if latest.pairwise_choice == human_pairwise[item.item_id]:
                    pairwise_matches += 1

            if report is not None:
                confirmed_w = set(review.confirmed_weakness_ids)
                rejected_w = set(review.rejected_weakness_ids)
                for finding in report.findings:
                    for weakness in finding.weaknesses:
                        if weakness.weakness_id in confirmed_w:
                            confidence_outcomes.append((finding.confidence, True))
                        elif weakness.weakness_id in rejected_w:
                            confidence_outcomes.append((finding.confidence, False))

        recall = (tp_critical / (tp_critical + fn_critical)) if (tp_critical + fn_critical) > 0 else None
        bins = self._calibration_bins(confidence_outcomes) if reviewed else []

        return EvaluatorReliabilityReport(
            rubric_version=self.rubric_version,
            model_names=sorted({r.model_name for r in runs if r.model_name}),
            total_runs=len(runs),
            human_reviewed_items=len(reviewed),
            repeated_run_consistency=consistency,
            human_ai_score_agreement=round(statistics.mean(score_agreements), 4) if score_agreements else None,
            false_positives=false_positives,
            false_negatives=false_negatives,
            critical_failure_recall=round(recall, 4) if recall is not None else None,
            pairwise_agreement=round(pairwise_matches / pairwise_total, 4) if pairwise_total else None,
            calibration_bins=bins,
            calibration_status="calibrated" if reviewed else "uncalibrated_no_human_labels",
            total_cost_usd=round(sum(r.cost_usd for r in runs), 6),
            total_latency_ms=round(sum(r.latency_ms for r in runs), 2),
        )

    @staticmethod
    def _mean_creative(scores: dict[EvaluationDimension, float | None]) -> float | None:
        vals = [scores[d] for d in CREATIVE_DIMENSIONS if scores.get(d) is not None]
        return round(statistics.mean(vals), 2) if vals else None

    @staticmethod
    def _repeated_run_consistency(runs: list[EvaluatorRunRecord]) -> float | None:
        groups: dict[tuple[str, str, str | None, str], list[EvaluatorRunRecord]] = defaultdict(list)
        for run in runs:
            groups[(run.item_id, run.evaluator_id, run.model_name, run.rubric_version)].append(run)
        item_consistencies: list[float] = []
        for group_runs in groups.values():
            if len(group_runs) < 2:
                continue
            ordered = sorted(group_runs, key=lambda r: r.run_id)
            for prev, curr in zip(ordered, ordered[1:]):
                common = [
                    (prev.scores[d], curr.scores[d])
                    for d in EvaluationDimension
                    if prev.scores.get(d) is not None and curr.scores.get(d) is not None
                ]
                if common:
                    mad = statistics.mean(abs(a - b) for a, b in common)
                    item_consistencies.append(max(0.0, 1.0 - mad / 10.0))
        return round(statistics.mean(item_consistencies), 4) if item_consistencies else None

    @staticmethod
    def _calibration_bins(outcomes: list[tuple[float, bool]]) -> list[CalibrationBin]:
        edges = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
        bins: list[CalibrationBin] = []
        for lo, hi in edges:
            members = [
                (conf, ok) for conf, ok in outcomes
                if (lo <= conf < hi) or (hi == 1.0 and conf == 1.0)
            ]
            bins.append(
                CalibrationBin(
                    lower_bound=lo,
                    upper_bound=hi,
                    sample_count=len(members),
                    mean_confidence=round(statistics.mean(c for c, _ in members), 4) if members else None,
                    empirical_accuracy=round(sum(1 for _, ok in members if ok) / len(members), 4) if members else None,
                )
            )
        return bins
