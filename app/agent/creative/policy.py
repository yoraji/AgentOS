import json
from pathlib import Path

from app.agent.creative.models import CreativeEvaluation, CreativeOutcome, CreativePolicy


def load_policy(path: Path | None = None, overrides: dict | None = None) -> CreativePolicy:
    data: dict = {}
    if path and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    if overrides:
        data.update(overrides)
    return CreativePolicy.model_validate(data)


def evaluate_policy(evaluation: CreativeEvaluation, policy: CreativePolicy) -> CreativeOutcome:
    scores = evaluation.dimension_scores
    unavailable = set(evaluation.capabilities_unavailable)

    if "missing_narration" in evaluation.critical_issues and policy.require_narration:
        return CreativeOutcome.NEEDS_REVISION

    if "speech_recognition_unverified" in unavailable and policy.require_transcript_verification:
        return CreativeOutcome.HUMAN_REVIEW_REQUIRED

    if "unsupported_claim" in evaluation.critical_issues:
        return CreativeOutcome.NEEDS_REVISION

    checks = [
        evaluation.overall_score >= policy.min_overall_score,
        scores.get("hook_strength", 0.0) >= policy.min_hook_score,
        scores.get("first_second_impact", 0.0) >= policy.min_first_second_score,
        scores.get("visual_quality", 0.0) >= policy.min_visual_score,
        scores.get("visual_variation", 0.0) >= policy.min_visual_variation_score,
        scores.get("story_progression", 0.0) >= policy.min_story_progression_score,
        scores.get("retention_structure", 0.0) >= policy.min_retention_structure_score,
        len(evaluation.critical_issues) <= policy.max_critical_issues,
    ]
    if policy.require_narration:
        checks.append(scores.get("audio_quality", 0.0) >= policy.min_audio_score)
        checks.append(scores.get("narration_quality", 0.0) >= policy.min_audio_score)

    if all(checks):
        if "evidence_verification_unavailable" in unavailable:
            return CreativeOutcome.HUMAN_REVIEW_REQUIRED
        return CreativeOutcome.APPROVED
    return CreativeOutcome.NEEDS_REVISION
