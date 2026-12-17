import re
from datetime import datetime, timezone
from pathlib import Path

from app.agent.creative.context_builder import EvaluationBundle, EvaluationContextBuilder
from app.agent.creative.contracts import (
    CREATIVE_DIMENSIONS,
    CriticalFailure,
    CriticalFailureCategory,
    EvaluationDimension as D,
    EvaluationFinding,
    EvaluationReport,
    EvaluationRubric,
    EvaluatedWeakness,
    EvaluatorConfig,
    FindingState,
    ObservationKind as K,
    TrackScores,
    VerificationAuthority,
)
from app.agent.creative.critic import CreativeCritic
from app.agent.creative.evidence import EvidenceBundle, build_evidence_observations
from app.agent.creative.gates import GateConfig, GateDecision, apply_gate_decision, evaluate_gate
from app.agent.creative.models import CreativeEvaluation, CreativeWeakness, ObservationSource, OwnerComponent, WeaknessSeverity
from app.agent.creative.policy import load_policy
from app.agent.creative.rubric import DEFAULT_RUBRIC
from app.agent.performance_intelligence import PerformanceIntelligence, video_growth_index
from app.config import Settings, get_settings


def _clamp10(v: float) -> float:
    return round(max(0.0, min(10.0, v)), 2)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


class EvaluationEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        context_builder: EvaluationContextBuilder | None = None,
        rubric: EvaluationRubric | None = None,
        gate_config: GateConfig | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = load_policy(self.settings.creative_policy_path)
        self.rubric = rubric or DEFAULT_RUBRIC
        self.context_builder = context_builder or EvaluationContextBuilder(self.settings, rubric=self.rubric, policy=self.policy)
        self.critic = CreativeCritic(self.settings, self.policy)
        self.gate_config = gate_config or GateConfig()

    async def evaluate_video(
        self,
        video_path: Path | str,
        *,
        profile_id: str | None = None,
        require_narration: bool = False,
        work_dir: Path | None = None,
        version: int = 1,
    ) -> tuple[EvaluationReport, GateDecision]:
        bundle = await self.context_builder.build(
            video_path,
            profile_id=profile_id,
            require_narration=require_narration,
            work_dir=work_dir,
            version=version,
        )
        evidence = build_evidence_observations(bundle)
        report = await self.build_report(bundle, evidence)
        decision = evaluate_gate(report, self.gate_config)
        return apply_gate_decision(report, decision), decision

    async def build_report(self, bundle: EvaluationBundle, evidence: EvidenceBundle) -> EvaluationReport:
        a = bundle.analysis
        ctx = bundle.context
        legacy: CreativeEvaluation | None = None
        legacy_error: str | None = None
        try:
            legacy = await self.critic.evaluate(
                a,
                lesson=bundle.lesson,
                quality=bundle.quality,
                brief=bundle.brief,
                audience=bundle.audience,
                production=bundle.production,
                require_narration=ctx.require_narration,
                version=ctx.version,
            )
        except Exception as exc:
            legacy_error = f"{type(exc).__name__}: {exc}"

        vlm_available = bool(a.frame_interpretations) and "vlm_scene_relevance_unavailable" not in a.capabilities_unavailable
        has_script = bool(ctx.script_text.strip()) or any(s.narration.strip() for s in a.scenes)
        has_transcript = bool(a.transcript and a.transcript.text.strip())
        evaluator = EvaluatorConfig(
            evaluator_id="agentos-multimodal-evaluator",
            role="primary",
            provider="local+openai" if vlm_available else "local",
            model_name=self.settings.creative_vision_model if vlm_available else "deterministic-rubric",
            available=True,
        )

        dim_obs: dict[D, list[str]] = {
            D.HOOK_STRENGTH: evidence.ids_in_window(0.0, min(3.0, a.duration_seconds), 0),
            D.STORYTELLING: evidence.ids_for_scene(None, {K.SCENE_BOUNDARY, K.FACTUAL_VERIFICATION}),
            D.NARRATIVE_COHERENCE: evidence.ids_for_scene(None, {K.SCENE_BOUNDARY}),
            D.EMOTIONAL_ENGAGEMENT: evidence.ids_for_scene(None, {K.VISUAL_SEMANTICS, K.SCENE_BOUNDARY}),
            D.VISUAL_RELEVANCE: evidence.ids_for_scene(None, {K.VISUAL_SEMANTICS, K.FRAME_SAMPLE}),
            D.VISUAL_VARIETY: evidence.ids_for_scene(None, {K.MOTION, K.VISUAL_REPETITION, K.SCENE_BOUNDARY}),
            D.PACING: evidence.ids_for_scene(None, {K.MOTION, K.AUDIO_SIGNAL, K.CAPTION_LAYOUT}),
            D.NARRATION_QUALITY: evidence.ids_for_scene(None, {K.SPEECH_TRANSCRIPT, K.AUDIO_SIGNAL}),
            D.AUDIO_QUALITY: evidence.ids_for_scene(None, {K.AUDIO_SIGNAL}),
            D.CAPTION_QUALITY: evidence.ids_for_scene(None, {K.CAPTION_LAYOUT, K.AUDIO_VISUAL_SYNC}),
            D.ENDING_EFFECTIVENESS: evidence.ids_for_scene(a.scenes[-1].scene_index if a.scenes else None, {K.SCENE_BOUNDARY}),
            D.FACTUAL_RELIABILITY: evidence.ids_for_scene(None, {K.FACTUAL_VERIFICATION}) or evidence.ids_for_scene(None, {K.SCENE_BOUNDARY}),
        }

        present_kinds = {o.kind for o in evidence.observations}
        ws_by_dim: dict[D, list[EvaluatedWeakness]] = {d: [] for d in D}
        if legacy is not None:
            for idx, w in enumerate(legacy.weaknesses, start=1):
                target_dim = self._route_legacy_weakness(w, vlm_available)
                if target_dim is None:
                    continue
                obs_ids = self._obs_for_weakness(w, target_dim, evidence, dim_obs[target_dim])
                ws_by_dim[target_dim].append(
                    EvaluatedWeakness(
                        weakness_id=f"w_{target_dim.value[:8]}_{idx:02d}",
                        dimension=target_dim,
                        description=w.description,
                        severity=w.severity,
                        observation_ids=obs_ids,
                        start_seconds=w.start_seconds,
                        end_seconds=w.end_seconds,
                        scene_index=w.scene_index,
                        owner_component=w.owner_component,
                        source=w.source,
                        is_speculative=w.is_speculative,
                        recommended_correction=w.recommended_correction,
                    )
                )

        self._add_caption_and_sync_weaknesses(bundle, evidence, ws_by_dim)

        scores: dict[D, float | None] = {}
        findings: list[EvaluationFinding] = []
        missing_kinds: list[K] = []
        semantic_limit = "No semantic LLM/VLM judge configured; structural and lexical proxies only."

        def emit(
            dim: D,
            score: float | None,
            explanation: str,
            confidence: float,
            *,
            limitations: list[str] | None = None,
            abstain_reason: str | None = None,
            source: ObservationSource = ObservationSource.MODEL,
        ) -> None:
            criterion = next(c for c in self.rubric.criteria if c.dimension == dim)
            if score is None:
                state = FindingState.EVALUATION_ERROR if legacy_error and dim in CREATIVE_DIMENSIONS else FindingState.INSUFFICIENT_EVIDENCE
                reason = f"Evaluation error: {legacy_error}" if state == FindingState.EVALUATION_ERROR else (abstain_reason or "Insufficient evidence.")
                findings.append(
                    EvaluationFinding(
                        finding_id=f"find_{dim.value}",
                        dimension=dim,
                        state=state,
                        abstained=True,
                        abstention_reason=reason[:500],
                        explanation=explanation,
                        observation_ids=dim_obs[dim],
                        confidence=0.0,
                        source=source,
                        limitations=limitations or [],
                    )
                )
                if dim in CREATIVE_DIMENSIONS or dim == D.FACTUAL_RELIABILITY:
                    missing_kinds.extend(k for k in criterion.required_observation_kinds if k not in present_kinds)
                scores[dim] = None
                return
            findings.append(
                EvaluationFinding(
                    finding_id=f"find_{dim.value}",
                    dimension=dim,
                    state=FindingState.EVALUATED,
                    score=_clamp10(score),
                    explanation=explanation,
                    observation_ids=dim_obs[dim],
                    confidence=round(max(0.0, min(1.0, confidence)), 2),
                    source=source,
                    limitations=limitations or [],
                    weaknesses=ws_by_dim[dim][:10],
                    recommended_corrections=list(dict.fromkeys(w.recommended_correction for w in ws_by_dim[dim][:5])),
                )
            )
            scores[dim] = _clamp10(score)

        def ls(key: str, default: float = 7.5) -> float:
            return legacy.dimension_scores.get(key, default) if legacy else default

        # 1. Hook strength
        if legacy_error:
            emit(D.HOOK_STRENGTH, None, "Hook evaluation failed.", 0.0)
        elif has_script or a.scenes:
            hook_s = 0.6 * ls("hook_strength") + 0.4 * ls("first_second_impact")
            lits = ["Uses opening motion, luminance, hook length, and lexical curiosity cues."]
            if not vlm_available:
                lits.append(semantic_limit)
            emit(
                D.HOOK_STRENGTH, hook_s,
                f"Opening 0-{min(3.0, a.duration_seconds):.1f}s evaluated for black/static frames, hook wording, and curiosity cues.",
                0.75 if not vlm_available else 0.85, limitations=lits,
            )
        else:
            emit(D.HOOK_STRENGTH, None, "No opening scene or hook text available.", 0.0, abstain_reason="No decodable scenes.")

        # 2. Storytelling & 3. Narrative coherence
        for dim in (D.STORYTELLING, D.NARRATIVE_COHERENCE):
            if legacy_error:
                emit(dim, None, f"{dim.value} evaluation failed.", 0.0)
            elif has_script:
                val = (0.6 * ls("story_progression") + 0.4 * ls("script_quality")) if dim == D.STORYTELLING else ls("story_progression")
                emit(
                    dim, val,
                    "Evaluated beat sequence (hook -> explanation -> example -> takeaway), adjacent-beat token overlap, and spoken clarity.",
                    0.7, limitations=[semantic_limit],
                )
            else:
                emit(dim, None, "No script or spoken narration available to assess narrative structure.", 0.0,
                     abstain_reason="Neither script metadata nor speech transcript is available.")

        # 4. Emotional engagement
        tones = [f.emotional_tone for f in a.frame_interpretations if f.emotional_tone]
        if tones and vlm_available:
            emit(
                D.EMOTIONAL_ENGAGEMENT, ls("emotional_engagement", 6.5),
                f"VLM observed {len(set(t.lower() for t in tones))} distinct emotional tones across keyframes.",
                0.65, source=ObservationSource.MODEL,
                limitations=["Model-interpreted emotional tone from sampled keyframes; not measured viewer response."],
            )
        else:
            emit(
                D.EMOTIONAL_ENGAGEMENT, None,
                "Structural proxies (curiosity hook, example beat, scene variety) were inspected, but subjective emotional resonance cannot be scored offline without a VLM/LLM.",
                0.0, abstain_reason="Semantic emotional appraisal requires a VLM/LLM or human review.",
                limitations=[semantic_limit],
            )

        # 5. Visual relevance
        rel_scores = [f.scene_relevance_score for f in a.frame_interpretations if f.scene_relevance_score is not None]
        if rel_scores and vlm_available:
            emit(
                D.VISUAL_RELEVANCE, sum(rel_scores) / len(rel_scores),
                f"VLM scene-to-narration relevance averaged {sum(rel_scores) / len(rel_scores):.2f}/10 across {len(rel_scores)} keyframes.",
                0.7, source=ObservationSource.MODEL,
                limitations=["Model-interpreted relevance on representative keyframes, not every frame."],
            )
        else:
            emit(
                D.VISUAL_RELEVANCE, None,
                "Keyframe sharpness, scene boundaries, and repetition were measured, but semantic visual-to-narration alignment was not inspected.",
                0.0, abstain_reason="Vision model unavailable; semantic visual relevance cannot be verified offline.",
                limitations=[semantic_limit],
            )

        # 6. Visual variety
        if legacy_error:
            emit(D.VISUAL_VARIETY, None, "Visual variety evaluation failed.", 0.0)
        else:
            vv = min(ls("visual_variation"), ls("brand_consistency", 8.5))
            frozen_s = sum(f.duration_seconds for f in a.frozen_intervals)
            emit(
                D.VISUAL_VARIETY, vv,
                f"Measured {len(a.scenes)} scenes, {frozen_s:.2f}s frozen intervals, and {len(a.repeated_scenes)} near-duplicate scene pairs.",
                0.92, limitations=["Ordinal rubric judgment over deterministic ROI-diff and frame-similarity measurements."],
            )

        # 7. Pacing
        if legacy_error:
            emit(D.PACING, None, "Pacing evaluation failed.", 0.0)
        else:
            fast_caps = [c for c in a.captions if c.reading_speed_ok is False]
            pace_s = ls("retention_structure") - (1.0 if fast_caps else 0.0)
            emit(
                D.PACING, pace_s,
                f"Evaluated frozen stretches, transition dips, silence gaps, and spoken word density ({len(ctx.script_text.split())} script words / {a.duration_seconds:.1f}s).",
                0.8, limitations=["Word-density pacing uses script length when TTS speech is unavailable."],
            )

        # 8. Narration quality
        if has_transcript and not legacy_error:
            narr_s = min(8.5, ls("narration_quality", 7.2))
            ws_n = ws_by_dim[D.NARRATION_QUALITY]
            for w in ws_n:
                if w.severity == WeaknessSeverity.MAJOR:
                    narr_s -= 1.5
            emit(
                D.NARRATION_QUALITY, narr_s,
                f"ASR transcript contains {len(a.transcript.text.split())} words across {len(a.transcript.segments)} timestamped segments; checked against script and jargon rules.",
                0.75,
                limitations=["Checks spoken-word accuracy and readability only; voice naturalness/prosody are not scored."],
            )
        else:
            emit(
                D.NARRATION_QUALITY, None,
                f"Audio narration status is '{a.audio.narration_status}'. Verified spoken-word narration could not be evaluated.",
                0.0,
                abstain_reason=(
                    "No speech detected in audio track." if a.audio.narration_status in ("ambient_pad_only", "silent", "no_audio_stream")
                    else "Speech detected but no ASR transcript is available."
                ),
                limitations=["Signal-level audio properties are reported separately under audio_quality."],
            )

        # 9. Audio quality
        if legacy_error:
            emit(D.AUDIO_QUALITY, None, "Audio evaluation failed.", 0.0)
        else:
            emit(
                D.AUDIO_QUALITY, ls("audio_quality"),
                f"Signal analysis: status={a.audio.narration_status}, mean={a.audio.mean_volume_db} dB, peak={a.audio.max_volume_db} dB, clipping={a.audio.clipping_ratio:.4f}, silences={len(a.audio.silence_intervals)}.",
                0.95, limitations=["Deterministic signal measurements, not a perceptual mean-opinion-score (MOS)."],
            )

        # 10. Caption quality
        if a.captions:
            cap_s = 9.5
            for c in a.captions:
                for issue in c.issues:
                    if "safe_zone" in issue:
                        cap_s -= 3.0
                    elif "reading_speed" in issue or "mismatch" in issue:
                        cap_s -= 2.0
                    else:
                        cap_s -= 1.0
            issues_total = sum(len(c.issues) for c in a.captions)
            has_asr = any(c.transcript_overlap is not None for c in a.captions)
            paraphrased = sum(
                1 for c in a.captions if c.transcript_overlap == 0.0 and (c.full_transcript_overlap or 0.0) == 0.0
            )
            cap_lims: list[str] = []
            if not has_asr:
                cap_lims.append("ASR unavailable: caption-to-speech timing consistency was not verified.")
            elif paraphrased:
                cap_lims.append(
                    f"{paraphrased} caption(s) share no verbatim words with the transcript (may be intentional editorial paraphrase or mismatch; semantic check requires VLM/LLM or human review)."
                )
            emit(
                D.CAPTION_QUALITY, cap_s,
                f"Checked {len(a.captions)} scene captions for word count (<=12), reading speed (<=20 chars/s, <=200 wpm), TikTok safe zones, and speech-window timing; {issues_total} issue(s) found.",
                0.85 if has_asr else 0.65,
                limitations=cap_lims,
            )
        else:
            emit(
                D.CAPTION_QUALITY, None,
                "No caption metadata or rendered overlay files were available; pixel OCR is not enabled.",
                0.0, abstain_reason="Caption text/timing metadata unavailable.",
            )

        # 11. Ending effectiveness
        closing = (a.scenes[-1].narration if a.scenes else "") or (bundle.lesson.beats[-1].narration if bundle.lesson else "")
        if legacy_error:
            emit(D.ENDING_EFFECTIVENESS, None, "Ending evaluation failed.", 0.0)
        elif closing.strip():
            emit(
                D.ENDING_EFFECTIVENESS, ls("payoff"),
                "Evaluated whether the closing beat resolves the hook with a concrete takeaway rather than engagement bait alone.",
                0.72, limitations=[semantic_limit],
            )
        else:
            emit(D.ENDING_EFFECTIVENESS, None, "No closing narration or caption available.", 0.0,
                 abstain_reason="Closing beat text unavailable.")

        # 12. Factual reliability
        critical_failures = self._technical_critical_failures(bundle, evidence)
        if bundle.brief is not None or (bundle.quality is not None and bundle.quality.evidence_metrics is not None):
            support_rate = 1.0
            conf = 0.7
            if legacy is not None:
                support_rate = float(legacy.factual_integrity.get("support_rate", 1.0))
                conf = float(legacy.factual_integrity.get("confidence", 0.7))
            elif bundle.quality is not None:
                support_rate = 1.0 - (bundle.quality.evidence_metrics.unsupported_rate if bundle.quality.evidence_metrics else 0.0)
                conf = bundle.quality.fact_check_score / 10.0
            fact_s = _clamp10(10.0 * support_rate)
            emit(
                D.FACTUAL_RELIABILITY, fact_s,
                f"EvidenceGraph verified script statements against retrieved sources ({len(evidence.fact_verdicts)} unsupported statement(s)).",
                conf, source=ObservationSource.DETERMINISTIC,
                limitations=["Verifies consistency with retrieved abstracts, not independent real-world truth."],
            )
            for i, (obs_id, verdict) in enumerate(evidence.fact_verdicts, start=1):
                if not verdict.supported:
                    critical_failures.append(
                        CriticalFailure(
                            failure_id=f"cf_unsupported_{i:02d}",
                            category=CriticalFailureCategory.FACTUAL,
                            code="unsupported_claim",
                            description=f"Unsupported statement: {verdict.sentence[:180]} ({verdict.reason[:200]})",
                            observation_ids=[obs_id],
                            verified_by=VerificationAuthority.EVIDENCE_GRAPH,
                            statement_verification=verdict,
                            blocks_automatically=True,
                        )
                    )
        else:
            emit(
                D.FACTUAL_RELIABILITY, None,
                "No ResearchBrief, QualityReport, or EvidenceGraph was found alongside the video.",
                0.0, source=ObservationSource.DETERMINISTIC,
                abstain_reason="Research evidence unavailable; factual claims cannot be verified.",
            )

        creative_evaluated = sum(1 for d in CREATIVE_DIMENSIONS if scores[d] is not None)
        creative_score = self.rubric.creative_score(ctx.profile_id, scores) if creative_evaluated >= 4 else None
        technical_score = self._technical_score(bundle)
        observed_perf = self._observed_performance(bundle)

        return EvaluationReport(
            report_id=f"eval_{a.sha256[:10]}_v{ctx.version}",
            context_id=ctx.context_id,
            video_id=ctx.video_id,
            version=ctx.version,
            duration_seconds=a.duration_seconds,
            rubric_version=self.rubric.rubric_version,
            profile_id=ctx.profile_id,
            evaluator=evaluator,
            observations=evidence.observations,
            findings=findings,
            critical_failures=critical_failures,
            track_scores=TrackScores(
                factual_integrity=self.rubric.factual_score(scores),
                technical_correctness=technical_score,
                creative_quality=creative_score,
                predicted_audience_potential=bundle.audience.audience_score if bundle.audience else None,
                observed_audience_performance=observed_perf,
            ),
            missing_evidence=list(dict.fromkeys(missing_kinds)),
            capabilities_unavailable=list(dict.fromkeys(
                a.capabilities_unavailable + ([] if vlm_available else ["semantic_llm_judge_unavailable"])
            )),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _route_legacy_weakness(w: CreativeWeakness, vlm_available: bool) -> D | None:
        if w.owner_component == OwnerComponent.RESEARCH_AGENT:
            return D.FACTUAL_RELIABILITY
        mapping = {
            "hook_strength": D.HOOK_STRENGTH,
            "first_second_impact": D.HOOK_STRENGTH,
            "retention_structure": D.PACING,
            "visual_variation": D.VISUAL_VARIETY,
            "audio_quality": D.AUDIO_QUALITY,
            "narration_quality": D.NARRATION_QUALITY,
            "payoff": D.ENDING_EFFECTIVENESS,
            "brand_consistency": D.VISUAL_VARIETY,
            "shareability": D.STORYTELLING,
        }
        if w.dimension in mapping:
            return mapping[w.dimension]
        if w.dimension == "story_progression":
            if vlm_available and w.source == ObservationSource.MODEL and "visual" in w.description.lower():
                return D.VISUAL_RELEVANCE
            return D.NARRATIVE_COHERENCE
        if w.dimension == "script_quality":
            return D.CAPTION_QUALITY if "caption" in w.description.lower() else D.STORYTELLING
        if w.dimension == "visual_quality":
            return D.PACING if "dip" in w.description.lower() else D.VISUAL_VARIETY
        if w.dimension == "emotional_engagement":
            return D.EMOTIONAL_ENGAGEMENT
        return D.STORYTELLING

    @staticmethod
    def _obs_for_weakness(w: CreativeWeakness, dim: D, ev: EvidenceBundle, fallback: list[str]) -> list[str]:
        kinds: set[K] | None = None
        if dim == D.VISUAL_VARIETY:
            kinds = {K.MOTION, K.VISUAL_REPETITION, K.FRAME_SAMPLE, K.VIDEO_METADATA}
        elif dim == D.PACING:
            kinds = {K.MOTION, K.FRAME_SAMPLE, K.AUDIO_SIGNAL, K.CAPTION_LAYOUT}
        elif dim == D.AUDIO_QUALITY:
            kinds = {K.AUDIO_SIGNAL}
        elif dim == D.HOOK_STRENGTH:
            kinds = {K.FRAME_SAMPLE, K.MOTION, K.SCENE_BOUNDARY}
        elif dim == D.VISUAL_RELEVANCE:
            kinds = {K.VISUAL_SEMANTICS, K.FRAME_SAMPLE}
        elif dim == D.FACTUAL_RELIABILITY:
            kinds = {K.FACTUAL_VERIFICATION}
        ids = ev.ids_in_window(w.start_seconds, w.end_seconds, w.scene_index, kinds)
        if not ids:
            ids = ev.ids_for_scene(w.scene_index, kinds) or fallback
        return ids[:12]

    @staticmethod
    def _add_caption_and_sync_weaknesses(
        bundle: EvaluationBundle, ev: EvidenceBundle, ws_by_dim: dict[D, list[EvaluatedWeakness]]
    ) -> None:
        a = bundle.analysis
        counter = 90
        for cap in a.captions:
            obs_ids = ev.ids_for_scene(cap.scene_index, {K.CAPTION_LAYOUT, K.AUDIO_VISUAL_SYNC})
            for issue in cap.issues:
                counter += 1
                owner = OwnerComponent.SCRIPT_AGENT
                if "safe_zone" in issue:
                    desc = f"Scene {cap.scene_index} overlay extends outside the TikTok safe zone."
                    sev = WeaknessSeverity.MAJOR
                    fix = "Keep caption and tag bounding boxes inside the configured TikTok safe area."
                elif "reading_speed" in issue:
                    desc = f"Scene {cap.scene_index} caption reading speed is {cap.chars_per_second} chars/s ({cap.words_per_minute} wpm), exceeding 20 chars/s."
                    sev = WeaknessSeverity.MAJOR
                    fix = "Shorten the caption or extend the scene duration so viewers can finish reading comfortably."
                elif "no_speech_in_caption_window" in issue:
                    desc = f"Scene {cap.scene_index} displays a caption for {cap.end_seconds - cap.start_seconds:.1f}s with no speech in its time window."
                    sev = WeaknessSeverity.MAJOR
                    owner = OwnerComponent.TTS_SERVICE
                    fix = "Generate narration covering this beat or tighten the scene duration to remove dead air."
                elif "caption_timing_drift" in issue:
                    desc = f"Scene {cap.scene_index} caption speech appears in a different scene's time window ({issue})."
                    sev = WeaknessSeverity.MAJOR
                    owner = OwnerComponent.RENDERER
                    fix = "Re-align caption overlays and scene durations with the spoken narration timestamps."
                else:
                    desc = f"Scene {cap.scene_index} caption has {cap.word_count} words (limit 12)."
                    sev = WeaknessSeverity.MINOR
                    fix = "Trim the on-screen caption to 6-10 punchy words."
                ws_by_dim[D.CAPTION_QUALITY].append(
                    EvaluatedWeakness(
                        weakness_id=f"w_caption_{counter:02d}",
                        dimension=D.CAPTION_QUALITY,
                        description=desc,
                        severity=sev,
                        observation_ids=obs_ids,
                        start_seconds=cap.start_seconds,
                        end_seconds=cap.end_seconds,
                        scene_index=cap.scene_index,
                        owner_component=owner,
                        source=ObservationSource.DETERMINISTIC,
                        recommended_correction=fix,
                    )
                )

        script_tokens = _tokens(bundle.context.script_text)
        spoken_tokens = _tokens(a.transcript.text) if a.transcript else set()
        if script_tokens and spoken_tokens:
            f1 = 2 * len(script_tokens & spoken_tokens) / (len(script_tokens) + len(spoken_tokens))
            obs_asr = ev.ids_for_scene(None, {K.SPEECH_TRANSCRIPT})
            if f1 < 0.35:
                ws_by_dim[D.NARRATION_QUALITY].append(
                    EvaluatedWeakness(
                        weakness_id="w_narration_script_drift",
                        dimension=D.NARRATION_QUALITY,
                        description=f"Spoken transcript diverges substantially from the approved script (token F1={f1:.2f}).",
                        severity=WeaknessSeverity.MAJOR,
                        observation_ids=obs_asr,
                        start_seconds=0.0,
                        end_seconds=a.duration_seconds,
                        owner_component=OwnerComponent.TTS_SERVICE,
                        source=ObservationSource.MODEL,
                        recommended_correction="Regenerate voiceover from the approved script or update the script and re-verify facts.",
                    )
                )

    @staticmethod
    def _technical_critical_failures(bundle: EvaluationBundle, ev: EvidenceBundle) -> list[CriticalFailure]:
        a = bundle.analysis
        failures: list[CriticalFailure] = []
        opening_blank = next((b for b in a.blank_intervals if b.start_seconds <= 0.25 and b.duration_seconds >= 0.4 and b.kind == "black"), None)
        if opening_blank is not None:
            idx = next((i for i, b in enumerate(a.blank_intervals) if b is opening_blank), 0)
            failures.append(
                CriticalFailure(
                    failure_id="cf_black_opening",
                    category=CriticalFailureCategory.TECHNICAL,
                    code="black_opening",
                    description=f"Video opens on a {opening_blank.duration_seconds:.2f}s black screen.",
                    observation_ids=[f"obs_blank_{idx:02d}"],
                    verified_by=VerificationAuthority.DETERMINISTIC_MEASUREMENT,
                    blocks_automatically=True,
                )
            )
        if not a.audio.has_audio_stream:
            failures.append(
                CriticalFailure(
                    failure_id="cf_missing_audio",
                    category=CriticalFailureCategory.TECHNICAL,
                    code="missing_audio_stream",
                    description="Video has no decodable audio stream.",
                    observation_ids=["obs_aud_stream"],
                    verified_by=VerificationAuthority.DETERMINISTIC_MEASUREMENT,
                    blocks_automatically=True,
                )
            )
        elif a.audio.narration_status == "silent":
            failures.append(
                CriticalFailure(
                    failure_id="cf_silent_audio",
                    category=CriticalFailureCategory.TECHNICAL,
                    code="silent_audio",
                    description="Audio track is silent across the entire video.",
                    observation_ids=["obs_aud_level", "obs_aud_speech"],
                    verified_by=VerificationAuthority.DETERMINISTIC_MEASUREMENT,
                    blocks_automatically=True,
                )
            )
        elif bundle.context.require_narration and a.audio.narration_status != "speech_detected":
            failures.append(
                CriticalFailure(
                    failure_id="cf_missing_narration",
                    category=CriticalFailureCategory.TECHNICAL,
                    code="missing_narration",
                    description=f"Spoken narration is required, but audio contains only '{a.audio.narration_status}'.",
                    observation_ids=["obs_aud_speech"],
                    verified_by=VerificationAuthority.DETERMINISTIC_MEASUREMENT,
                    blocks_automatically=True,
                )
            )
        return failures

    @staticmethod
    def _technical_score(bundle: EvaluationBundle) -> float:
        a = bundle.analysis
        score = 10.0
        if not a.audio.has_audio_stream or a.audio.narration_status == "silent":
            score -= 5.0
        if any(b.start_seconds <= 0.25 and b.duration_seconds >= 0.4 and b.kind == "black" for b in a.blank_intervals):
            score -= 4.0
        if bundle.context.require_narration and a.audio.narration_status not in ("speech_detected", "silent", "no_audio_stream"):
            score -= 3.0
        if a.audio.clipping_ratio > 0.02:
            score -= 2.0
        if len(a.blank_intervals) > 1:
            score -= 1.0
        frozen_ratio = sum(f.duration_seconds for f in a.frozen_intervals) / max(0.1, a.duration_seconds)
        score -= min(3.0, frozen_ratio * 5.0)
        return _clamp10(score)

    def _observed_performance(self, bundle: EvaluationBundle) -> float | None:
        run_id = Path(bundle.analysis.video_path).parent.name
        try:
            videos = PerformanceIntelligence(self.settings).load_videos()
        except ValueError:
            return None
        for v in videos:
            if v.run_id == run_id:
                return video_growth_index(v)
        return None
