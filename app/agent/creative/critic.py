import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.creative.models import (
    CreativeEvaluation,
    CreativeOutcome,
    CreativePolicy,
    CreativeWeakness,
    ObservationSource,
    OwnerComponent,
    RetentionRiskPoint,
    SceneEvaluation,
    VideoAnalysisReport,
    WeaknessSeverity,
)
from app.agent.creative.policy import evaluate_policy, load_policy
from app.agent.creative.video_analyzer import VideoAnalyzer
from app.agent.critic import BANNED_CLICHES, UNEXPLAINED_JARGON
from app.agent.evidence_graph import EvidenceGraph
from app.config import Settings, get_settings
from app.schemas import AudienceAssessment, LessonPackage, ProductionResult, QualityReport, ResearchBrief

DIMENSION_WEIGHTS: dict[str, float] = {
    "hook_strength": 0.12,
    "first_second_impact": 0.08,
    "story_progression": 0.10,
    "retention_structure": 0.10,
    "visual_quality": 0.08,
    "visual_variation": 0.08,
    "audio_quality": 0.08,
    "narration_quality": 0.07,
    "script_quality": 0.07,
    "emotional_engagement": 0.06,
    "payoff": 0.06,
    "shareability": 0.05,
    "brand_consistency": 0.05,
}

GENERIC_OPENERS = (
    "hey everyone",
    "hi guys",
    "welcome back",
    "in this video",
    "today we are going",
    "today we're going",
    "let's talk about",
    "have you ever wondered",
)


def _clamp(value: float) -> float:
    return round(max(0.0, min(10.0, value)), 2)


class CreativeCritic:
    def __init__(self, settings: Settings | None = None, policy: CreativePolicy | None = None) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_policy(self.settings.creative_policy_path)
        self.analyzer = VideoAnalyzer(self.settings, self.policy)

    async def evaluate(
        self,
        video: VideoAnalysisReport | Path | str,
        lesson: LessonPackage | None = None,
        quality: QualityReport | None = None,
        brief: ResearchBrief | None = None,
        audience: AudienceAssessment | None = None,
        production: ProductionResult | None = None,
        require_narration: bool | None = None,
        version: int = 1,
        work_dir: Path | None = None,
    ) -> CreativeEvaluation:
        if isinstance(video, VideoAnalysisReport):
            report = video
        else:
            report = await self.analyzer.analyze(video, work_dir=work_dir)

        run_dir = Path(report.video_path).parent
        lesson = lesson or self._load_model(run_dir / "lesson.json", LessonPackage)
        quality = quality or self._load_latest_quality(run_dir)
        brief = brief or self._load_model(run_dir / "research_brief.json", ResearchBrief)
        audience = audience or self._load_model(run_dir / "audience_assessment.json", AudienceAssessment)
        production = production or self._load_model(run_dir / "production_result.json", ProductionResult)

        must_speak = self.policy.require_narration if require_narration else False
        if production is not None and production.tts_provider not in (None, "offline_ambient"):
            must_speak = True

        scores: dict[str, float] = {}
        sources: dict[str, ObservationSource] = {}
        strengths: list[str] = []
        weaknesses: list[CreativeWeakness] = []
        critical: list[str] = []
        risks: list[RetentionRiskPoint] = []
        unavailable = list(report.capabilities_unavailable)

        def add_weakness(
            dimension: str,
            description: str,
            severity: WeaknessSeverity,
            impact: str,
            correction: str,
            owner: OwnerComponent,
            start: float | None = None,
            end: float | None = None,
            scene_index: int | None = None,
            source: ObservationSource = ObservationSource.DETERMINISTIC,
            speculative: bool = False,
        ) -> None:
            beat_id = None
            if scene_index is not None and 0 <= scene_index < len(report.scenes):
                beat_id = report.scenes[scene_index].beat_id
            weaknesses.append(
                CreativeWeakness(
                    weakness_id=f"w-{len(weaknesses) + 1:02d}",
                    dimension=dimension,
                    description=description,
                    severity=severity,
                    start_seconds=round(start, 3) if start is not None else None,
                    end_seconds=round(end, 3) if end is not None else None,
                    scene_index=scene_index,
                    beat_id=beat_id,
                    viewer_impact=impact,
                    recommended_correction=correction,
                    owner_component=owner,
                    source=source,
                    is_speculative=speculative,
                )
            )
            if severity == WeaknessSeverity.CRITICAL:
                critical.append(weaknesses[-1].weakness_id)

        opening_blank = next(
            (b for b in report.blank_intervals if b.start_seconds <= 0.25 and b.duration_seconds >= 0.4),
            None,
        )
        dark_opening = report.opening_luma is not None and report.opening_luma < 18.0
        static_opening = report.opening_center_diff is not None and report.opening_center_diff <= self.policy.static_diff_threshold

        hook_narration = report.scenes[0].narration if report.scenes else (lesson.beats[0].narration if lesson else "")
        hook_caption = report.scenes[0].caption if report.scenes else (lesson.beats[0].caption if lesson else "")
        hook_words = len(hook_narration.split())
        hook_low = hook_narration.lower().strip()
        has_cliche = any(c in hook_low for c in BANNED_CLICHES)
        has_generic_opener = any(hook_low.startswith(g) for g in GENERIC_OPENERS)
        has_curiosity = ("?" in hook_narration) or any(
            cue in hook_low
            for cue in ("wrong", "myth", "actually", "real", "brain", "secret", "strange", "truth", "happens", "why", "how", "what", "nobody", "stop")
        )

        hook_score = 7.5
        hook_sources = [ObservationSource.DETERMINISTIC]
        if not hook_narration and not hook_caption:
            hook_score -= 2.0
            add_weakness(
                "hook_strength",
                "Opening scene has no hook narration or caption.",
                WeaknessSeverity.MAJOR,
                "Viewer receives no reason to stop scrolling in the first seconds.",
                "Write a single concrete curiosity-gap line of <=13 words and pair it with a visible question or stakes caption.",
                OwnerComponent.SCRIPT_AGENT,
                start=0.0,
                end=report.scenes[0].end_seconds if report.scenes else 2.0,
                scene_index=0,
            )
        else:
            if hook_words > 15:
                hook_score -= 1.8
                add_weakness(
                    "hook_strength",
                    f"Opening hook is {hook_words} words long; viewers decide within 1-2 seconds.",
                    WeaknessSeverity.MAJOR,
                    "The premise takes too long to land, increasing early swipe-away risk.",
                    "Cut the opening line to one sharp question or surprising statement of 13 words or fewer.",
                    OwnerComponent.SCRIPT_AGENT,
                    start=0.0,
                    end=report.scenes[0].end_seconds if report.scenes else None,
                    scene_index=0,
                    speculative=True,
                )
            elif hook_words > 13:
                hook_score -= 0.8
            if has_cliche:
                hook_score -= 2.0
                add_weakness(
                    "hook_strength",
                    "Opening relies on a generic motivational cliché or engagement bait.",
                    WeaknessSeverity.MAJOR,
                    "Predictable phrasing signals generic content and fails to create a specific curiosity gap.",
                    "Replace the cliché with a specific tension, myth, or concrete stake from the verified lesson.",
                    OwnerComponent.SCRIPT_AGENT,
                    start=0.0,
                    end=report.scenes[0].end_seconds if report.scenes else None,
                    scene_index=0,
                )
            elif has_generic_opener:
                hook_score -= 1.5
                add_weakness(
                    "hook_strength",
                    f"Opening starts with a generic greeting/opener: '{hook_narration[:48]}'.",
                    WeaknessSeverity.MAJOR,
                    "Greetings waste the first second without establishing stakes or curiosity.",
                    "Delete the greeting and open directly on the surprising question or consequence.",
                    OwnerComponent.SCRIPT_AGENT,
                    start=0.0,
                    end=report.scenes[0].end_seconds if report.scenes else None,
                    scene_index=0,
                )
            elif has_curiosity:
                hook_score += 1.2
                strengths.append("Opening line establishes a clear question or curiosity gap.")
            if hook_caption and len(hook_caption.split()) <= 12:
                hook_score += 0.5

        if opening_blank:
            hook_score -= 3.0
            add_weakness(
                "hook_strength",
                f"Video opens with a {opening_blank.duration_seconds:.2f}s {opening_blank.kind} screen (0.00s-{opening_blank.end_seconds:.2f}s).",
                WeaknessSeverity.CRITICAL,
                "The first second shows nothing, so scrolling viewers see a dead frame before the hook arrives.",
                "Remove the black lead-in and start frame 0 on the illustrated hook scene.",
                OwnerComponent.RENDERER,
                start=opening_blank.start_seconds,
                end=opening_blank.end_seconds,
                scene_index=0,
            )
        elif dark_opening:
            hook_score -= 1.0
            add_weakness(
                "first_second_impact",
                f"Opening frame is very dark (mean luma {report.opening_luma:.1f}/255).",
                WeaknessSeverity.MINOR,
                "Low-contrast mobile screens may render the opening as nearly black.",
                "Brighten the hook keyframe's focal subject and rim lighting.",
                OwnerComponent.PRODUCTION_AGENT,
                start=0.0,
                end=min(1.0, report.duration_seconds),
                scene_index=0,
            )

        first_second = 8.5
        if opening_blank:
            first_second = 1.0
        else:
            if dark_opening:
                first_second -= 1.5
            if static_opening and not opening_blank:
                first_second -= 1.5
                add_weakness(
                    "first_second_impact",
                    f"First second has minimal visual motion (center diff {report.opening_center_diff:.2f}).",
                    WeaknessSeverity.MINOR,
                    "A static first frame gives no motion cue to interrupt scrolling.",
                    "Start the hook with an immediate camera push or an expressive focal action.",
                    OwnerComponent.RENDERER,
                    start=0.0,
                    end=min(1.0, report.duration_seconds),
                    scene_index=0,
                )

        scores["hook_strength"] = _clamp(hook_score)
        scores["first_second_impact"] = _clamp(first_second)
        sources["hook_strength"] = ObservationSource.DETERMINISTIC
        sources["first_second_impact"] = ObservationSource.DETERMINISTIC

        total_frozen = sum(f.duration_seconds for f in report.frozen_intervals)
        frozen_ratio = total_frozen / max(0.1, report.duration_seconds)
        variation_score = 8.8
        visual_score = 8.5
        retention_score = 8.8

        for pair in report.repeated_scenes:
            variation_score -= 2.2
            scene_b = report.scenes[pair.scene_b] if pair.scene_b < len(report.scenes) else None
            add_weakness(
                "visual_variation",
                f"Scene {pair.scene_b} is visually near-identical to scene {pair.scene_a} (similarity {pair.similarity:.3f}).",
                WeaknessSeverity.MAJOR,
                "Repeated compositions make the middle of the video feel static and padded.",
                f"Give {scene_b.beat_id if scene_b else f'scene {pair.scene_b}'} a distinct camera angle or visual metaphor, or merge redundant narration.",
                OwnerComponent.SCRIPT_AGENT if self._narration_repeats(report, pair.scene_a, pair.scene_b) else OwnerComponent.PRODUCTION_AGENT,
                start=scene_b.start_seconds if scene_b else None,
                end=scene_b.end_seconds if scene_b else None,
                scene_index=pair.scene_b,
            )

        for frozen in report.frozen_intervals:
            penalty = min(2.5, 0.6 + frozen.duration_seconds * 0.25)
            retention_score -= penalty
            variation_score -= min(1.5, frozen.duration_seconds * 0.15)
            add_weakness(
                "retention_structure",
                f"Visuals remain essentially static for {frozen.duration_seconds:.2f}s ({frozen.start_seconds:.2f}s-{frozen.end_seconds:.2f}s"
                + (f", scene {frozen.scene_index}" if frozen.scene_index is not None else "")
                + ").",
                WeaknessSeverity.MAJOR if frozen.duration_seconds >= 3.0 else WeaknessSeverity.MINOR,
                "Dead visual time removes pattern interruption and invites viewer drop-off.",
                "Keep camera motion active across the full beat duration (avoid zoom saturation) and add a mid-beat visual or caption change.",
                OwnerComponent.RENDERER,
                start=frozen.start_seconds,
                end=frozen.end_seconds,
                scene_index=frozen.scene_index,
                speculative=True,
            )
            risks.append(
                RetentionRiskPoint(
                    timestamp=frozen.start_seconds,
                    scene_index=frozen.scene_index,
                    reason=f"{frozen.duration_seconds:.2f}s of near-zero visual change",
                    severity=WeaknessSeverity.MAJOR if frozen.duration_seconds >= 3.0 else WeaknessSeverity.MINOR,
                )
            )

        transition_dips = [
            b for b in report.blank_intervals
            if not (opening_blank and b.start_seconds == opening_blank.start_seconds and b.end_seconds == opening_blank.end_seconds)
        ]
        for dip in transition_dips:
            retention_score -= 0.8
            visual_score -= 0.6
            add_weakness(
                "visual_quality",
                f"{dip.kind.title()} frame dip at {dip.start_seconds:.2f}s-{dip.end_seconds:.2f}s during scene transition.",
                WeaknessSeverity.MINOR,
                "Per-segment fade-to-black creates a visible blink between every scene.",
                "Use direct cuts (or brief cross-dissolves) between illustrated scenes instead of fading every segment to black.",
                OwnerComponent.RENDERER,
                start=dip.start_seconds,
                end=dip.end_seconds,
            )

        if (report.width, report.height) != (1080, 1920):
            visual_score -= 0.5
        sharpness_values = [s.sharpness_score for s in report.scenes if s.sharpness_score is not None]
        if sharpness_values and statistics.mean(sharpness_values) < 3.0:
            visual_score -= 1.5
            add_weakness(
                "visual_quality",
                f"Scene keyframes are soft or low-detail (mean edge sharpness {statistics.mean(sharpness_values):.2f}).",
                WeaknessSeverity.MAJOR,
                "Blurry or low-detail frames reduce cinematic impact on high-density phone screens.",
                "Regenerate soft scene plates at full 1080x1920 resolution with sharper focal lighting.",
                OwnerComponent.PRODUCTION_AGENT,
            )
        if not report.repeated_scenes and not report.frozen_intervals:
            strengths.append("Distinct scene compositions with continuous visual motion across beats.")
        if opening_blank is None and not dark_opening:
            strengths.append("First frame is visible and lit immediately at 0:00.")

        full_narration = " ".join(s.narration for s in report.scenes if s.narration) or (lesson.full_narration if lesson else "")
        low_full = full_narration.lower()
        words = len(full_narration.split())
        wps = words / max(1.0, report.duration_seconds)
        target_dur = (lesson.target_duration_seconds if lesson and lesson.target_duration_seconds else round(report.duration_seconds))

        story_score = 7.8
        if lesson:
            types = [b.beat_type.value for b in lesson.beats]
            if types and types[0] == "hook" and types[-1] == "takeaway" and len(types) >= 3:
                story_score += 1.0
                strengths.append("Narrative follows hook -> development -> takeaway structure.")
            else:
                story_score -= 1.5
                add_weakness(
                    "story_progression",
                    f"Beat sequence {types} does not open with a hook and close with a takeaway.",
                    WeaknessSeverity.MAJOR,
                    "Without a clear arc, the explanation feels unstructured.",
                    "Order beats as hook -> explanation -> concrete example -> takeaway.",
                    OwnerComponent.SCRIPT_AGENT,
                )
            for i in range(1, len(lesson.beats)):
                prev_tokens = set(re.findall(r"[a-z0-9]+", lesson.beats[i - 1].narration.lower()))
                cur_tokens = set(re.findall(r"[a-z0-9]+", lesson.beats[i].narration.lower()))
                overlap = len(prev_tokens & cur_tokens) / max(1, len(prev_tokens | cur_tokens))
                if overlap > 0.65:
                    story_score -= 1.5
                    add_weakness(
                        "story_progression",
                        f"Beat {i} repeats beat {i - 1} without adding a new idea (token overlap {overlap:.2f}).",
                        WeaknessSeverity.MAJOR,
                        "Re-explaining the same point stalls narrative momentum.",
                        f"Replace beat {i} with a concrete example, consequence, or new angle that advances the story.",
                        OwnerComponent.SCRIPT_AGENT,
                        scene_index=i,
                    )

        vlm_relevance = [f.scene_relevance_score for f in report.frame_interpretations if f.scene_relevance_score is not None]
        if vlm_relevance:
            mean_rel = statistics.mean(vlm_relevance)
            story_score = 0.6 * story_score + 0.4 * mean_rel
            sources["story_progression"] = ObservationSource.MODEL
            for interp in report.frame_interpretations:
                if interp.scene_relevance_score is not None and interp.scene_relevance_score < 5.0 and interp.scene_index is not None:
                    add_weakness(
                        "story_progression",
                        f"Scene {interp.scene_index} visual does not clearly communicate its narration (VLM relevance {interp.scene_relevance_score:.1f}/10): {interp.description}",
                        WeaknessSeverity.MAJOR,
                        "Viewers must work harder to connect what they hear with what they see.",
                        "Rewrite this beat's visual prompt to depict the exact action or metaphor described in its narration.",
                        OwnerComponent.PRODUCTION_AGENT,
                        scene_index=interp.scene_index,
                        source=ObservationSource.MODEL,
                    )
        else:
            sources["story_progression"] = ObservationSource.DETERMINISTIC

        if wps < 1.1 and full_narration:
            retention_score -= 1.5
            add_weakness(
                "retention_structure",
                f"Spoken density is low ({words} words across {report.duration_seconds:.1f}s = {wps:.2f} words/s).",
                WeaknessSeverity.MAJOR,
                "Long gaps between ideas create dead air and slow pacing.",
                "Tighten beat durations or enrich narration so each scene delivers one clear idea at ~2.0-2.6 words/s.",
                OwnerComponent.SCRIPT_AGENT,
            )
        elif wps > 3.6:
            retention_score -= 1.2
            add_weakness(
                "retention_structure",
                f"Spoken density is very high ({wps:.2f} words/s).",
                WeaknessSeverity.MINOR,
                "Rushed narration is hard to follow on a single mobile viewing.",
                "Split dense sentences across beats or trim secondary clauses.",
                OwnerComponent.SCRIPT_AGENT,
            )

        scores["story_progression"] = _clamp(story_score)
        scores["retention_structure"] = _clamp(retention_score)
        scores["visual_quality"] = _clamp(visual_score)
        scores["visual_variation"] = _clamp(variation_score)
        sources["retention_structure"] = ObservationSource.DETERMINISTIC
        sources["visual_quality"] = ObservationSource.DETERMINISTIC
        sources["visual_variation"] = ObservationSource.DETERMINISTIC

        audio = report.audio
        audio_score = 8.5
        narration_score = 8.0
        if not audio.has_audio_stream or audio.narration_status == "silent":
            audio_score = 0.5 if not audio.has_audio_stream else 1.5
            narration_score = 0.5
            if "missing_narration" not in critical:
                critical.append("missing_narration")
            add_weakness(
                "audio_quality",
                "Rendered video has no audible narration track." if audio.has_audio_stream else "Rendered video has no audio stream.",
                WeaknessSeverity.CRITICAL,
                "Viewers cannot hear the story; retention collapses immediately.",
                "Generate a clear spoken voiceover for every beat and verify non-silent audio levels before rendering.",
                OwnerComponent.TTS_SERVICE,
                start=0.0,
                end=report.duration_seconds,
            )
        elif audio.narration_status == "ambient_pad_only":
            audio_score = 5.0
            narration_score = 4.0
            if "asr_transcription_unavailable" in unavailable:
                unavailable.remove("asr_transcription_unavailable")
            if must_speak and "missing_narration" not in critical:
                critical.append("missing_narration")
            add_weakness(
                "audio_quality",
                "Audio track contains only a low-frequency ambient pad; no speech signal was detected.",
                WeaknessSeverity.CRITICAL if must_speak else WeaknessSeverity.MAJOR,
                "Without spoken narration, viewers must read captions alone and miss vocal emphasis.",
                "Configure a speech TTS provider (ElevenLabs or OpenAI TTS) or add a verified narration track; do not treat the ambient pad as voiceover.",
                OwnerComponent.TTS_SERVICE,
                start=0.0,
                end=report.duration_seconds,
            )
        elif audio.speech_detected:
            strengths.append("Audio track contains speech-band modulated narration.")
            if "asr_transcription_unavailable" in unavailable:
                unavailable.append("speech_recognition_unverified")

        if audio.clipping_ratio > 0.02:
            audio_score -= min(4.0, audio.clipping_ratio * 20.0)
            add_weakness(
                "audio_quality",
                f"Audio clipping detected on {audio.clipping_ratio * 100:.1f}% of samples (max {audio.max_volume_db} dB).",
                WeaknessSeverity.MAJOR,
                "Distorted audio sounds harsh and fatiguing on phone speakers.",
                "Normalize narration to -16 LUFS / -1.5 dB true peak and regenerate any clipped TTS segments.",
                OwnerComponent.TTS_SERVICE,
            )
        if audio.mean_volume_db is not None and audio.has_audio_stream and audio.narration_status != "silent":
            if audio.mean_volume_db < -32.0:
                audio_score -= 2.0
                add_weakness(
                    "audio_quality",
                    f"Audio is very quiet (mean {audio.mean_volume_db} dB).",
                    WeaknessSeverity.MAJOR,
                    "Viewers in noisy environments cannot hear the narration clearly.",
                    "Raise narration gain and normalize loudness to around -16 LUFS.",
                    OwnerComponent.TTS_SERVICE,
                )
        long_silences = [(s, e) for s, e in audio.silence_intervals if e - s >= 1.5 and s > 0.5]
        for s, e in long_silences:
            audio_score -= 1.0
            retention_score = _clamp(retention_score - 1.0)
            risks.append(
                RetentionRiskPoint(
                    timestamp=s,
                    reason=f"{e - s:.2f}s audio silence gap",
                    severity=WeaknessSeverity.MINOR,
                )
            )

        scores["audio_quality"] = _clamp(audio_score)
        sources["audio_quality"] = ObservationSource.DETERMINISTIC

        script_score = 8.8
        if full_narration:
            low_full = full_narration.lower()
            jargon = [j for j in UNEXPLAINED_JARGON if j in low_full]
            cliches = [c for c in BANNED_CLICHES if c in low_full]
            long_caps = [s.caption for s in report.scenes if len(s.caption.split()) > 12]
            if jargon:
                script_score -= 1.2
                narration_score -= 1.0
                add_weakness(
                    "script_quality",
                    f"Unexplained technical jargon in narration: {', '.join(jargon)}.",
                    WeaknessSeverity.MINOR,
                    "General audiences disengage when terms are not explained in plain English.",
                    "Replace or immediately define each technical term with an everyday analogy.",
                    OwnerComponent.SCRIPT_AGENT,
                )
            if cliches:
                script_score -= 1.5
                add_weakness(
                    "script_quality",
                    f"Generic motivational clichés or engagement bait: {', '.join(cliches)}.",
                    WeaknessSeverity.MAJOR,
                    "Clichés weaken originality and make the ending feel formulaic.",
                    "Replace clichés with a concrete, specific insight drawn from the verified evidence.",
                    OwnerComponent.SCRIPT_AGENT,
                )
            if long_caps:
                script_score -= 0.8
                add_weakness(
                    "script_quality",
                    f"{len(long_caps)} on-screen caption(s) exceed 12 words.",
                    WeaknessSeverity.MINOR,
                    "Long captions are hard to read before the scene changes.",
                    "Trim captions to 6-10 punchy words that reinforce the narration.",
                    OwnerComponent.SCRIPT_AGENT,
                )
            avg_sentence_words = statistics.mean(len(s.split()) for s in re.split(r"[.!?]+", full_narration) if s.strip())
            if avg_sentence_words > 24:
                narration_score -= 1.2
                add_weakness(
                    "narration_quality",
                    f"Average sentence length is {avg_sentence_words:.1f} words, which is hard to pace naturally.",
                    WeaknessSeverity.MINOR,
                    "Long compound sentences sound breathless and academic when spoken.",
                    "Split long sentences into short, conversational spoken lines.",
                    OwnerComponent.SCRIPT_AGENT,
                )
        if audio.narration_status == "ambient_pad_only":
            pass
        elif not audio.speech_detected:
            narration_score = min(narration_score, 3.0)
        else:
            narration_score = min(narration_score, 7.2)
            sources["narration_quality"] = ObservationSource.DETERMINISTIC

        scores["script_quality"] = _clamp(script_score)
        scores["narration_quality"] = _clamp(narration_score)
        sources["script_quality"] = ObservationSource.DETERMINISTIC
        if "narration_quality" not in sources:
            sources["narration_quality"] = ObservationSource.DETERMINISTIC

        emotional_score = 6.2
        tones = [f.emotional_tone for f in report.frame_interpretations if f.emotional_tone]
        if tones:
            unique_tones = len(set(t.lower() for t in tones))
            emotional_score = _clamp(5.5 + min(3.0, unique_tones * 0.8) + (mean_rel - 5.0) * 0.2 if vlm_relevance else 6.5)
            sources["emotional_engagement"] = ObservationSource.MODEL
        else:
            if has_curiosity:
                emotional_score += 0.8
            if lesson and lesson.beats and any(b.beat_type.value == "example" for b in lesson.beats):
                emotional_score += 0.8
            if len(report.scenes) >= 3 and len(report.repeated_scenes) == 0:
                emotional_score += 0.5
            sources["emotional_engagement"] = ObservationSource.DETERMINISTIC
        scores["emotional_engagement"] = _clamp(emotional_score)

        payoff_score = 7.5
        closing_text = (report.scenes[-1].narration if report.scenes else "") or (lesson.beats[-1].narration if lesson else "")
        closing_low = closing_text.lower()
        cta_pos = min((p for p in (closing_low.find("follow"), closing_low.find("subscribe")) if p >= 0), default=-1)
        lead_text = closing_low[:cta_pos] if cta_pos >= 0 else closing_low
        substantive_lead = len(lead_text.split()) >= 8 and ("." in lead_text or "!" in lead_text or cta_pos > 0)
        has_takeaway = substantive_lead or any(k in closing_low for k in ("remember", "so ", "takeaway", "start", "try", "test", "check", "next time", "that's why", "this means"))
        has_cta_only = ("follow" in closing_low or "subscribe" in closing_low) and not has_takeaway
        if has_takeaway:
            payoff_score += 1.0
            strengths.append("Ending resolves the lesson with a concrete takeaway.")
        elif has_cta_only:
            payoff_score -= 2.0
            add_weakness(
                "payoff",
                "Closing beat asks for a follow without delivering a concrete takeaway or payoff.",
                WeaknessSeverity.MAJOR,
                "Viewers who stayed for the answer feel the ending was an engagement bait rather than a reward.",
                "Resolve the opening question with one specific, memorable insight before any invitation to follow.",
                OwnerComponent.SCRIPT_AGENT,
                start=report.scenes[-1].start_seconds if report.scenes else None,
                end=report.duration_seconds,
                scene_index=len(report.scenes) - 1 if report.scenes else None,
            )
        else:
            payoff_score -= 1.2
            add_weakness(
                "payoff",
                "Closing beat does not clearly resolve the opening curiosity gap.",
                WeaknessSeverity.MINOR,
                "The video ends without a satisfying mental payoff.",
                "Tie the final sentence directly back to the hook's question with one actionable takeaway.",
                OwnerComponent.SCRIPT_AGENT,
                start=report.scenes[-1].start_seconds if report.scenes else None,
                end=report.duration_seconds,
                scene_index=len(report.scenes) - 1 if report.scenes else None,
            )
        if report.scenes and report.scenes[-1].frozen_seconds >= 4.0:
            payoff_score -= 1.0
        scores["payoff"] = _clamp(payoff_score)
        sources["payoff"] = ObservationSource.DETERMINISTIC

        share_score = 6.0
        share_source = ObservationSource.DETERMINISTIC
        if audience is not None:
            share_score = 0.5 * audience.shareability_potential + 0.3 * audience.practical_value + 0.2 * audience.emotional_appeal
            share_source = ObservationSource.MODEL
        elif any(k in low_full for k in ("you", "your", "brain", "habit", "mistake", "secret", "actually")):
            share_score = 7.2
        scores["shareability"] = _clamp(share_score)
        sources["shareability"] = share_source

        brand_score = 8.5
        aspect = report.width / max(1, report.height)
        if abs(aspect - 9 / 16) > 0.03:
            brand_score -= 2.5
            add_weakness(
                "brand_consistency",
                f"Output aspect ratio {report.width}x{report.height} is not 9:16 vertical.",
                WeaknessSeverity.MAJOR,
                "Non-vertical video leaves black bars or crops poorly in the TikTok feed.",
                "Render at 1080x1920 (9:16).",
                OwnerComponent.RENDERER,
            )
        if lesson:
            prompts = " ".join([b.visual_prompt.lower() for b in lesson.beats] + [lesson.anime_background_prompt.lower()])
            if "anime" not in prompts and "sensei" not in prompts and "mentor" not in prompts:
                brand_score -= 1.5
                add_weakness(
                    "brand_consistency",
                    "Visual prompts do not reference the Sensei anime cinematic identity.",
                    WeaknessSeverity.MINOR,
                    "Inconsistent art direction weakens channel recognition.",
                    "Anchor scene prompts in the Sensei character and cinematic cel-shaded anime style.",
                    OwnerComponent.PRODUCTION_AGENT,
                )
        scores["brand_consistency"] = _clamp(brand_score)
        sources["brand_consistency"] = ObservationSource.DETERMINISTIC

        factual = self._check_factual_integrity(full_narration, brief, quality)
        if factual["unsupported_sentences"]:
            critical.append("unsupported_claim")
            for sent in factual["unsupported_sentences"][:3]:
                scene_idx = next((s.scene_index for s in report.scenes if sent[:40] in s.narration), None)
                add_weakness(
                    "script_quality",
                    f"Unsupported factual statement: '{sent[:140]}' ({factual['reason']})",
                    WeaknessSeverity.CRITICAL,
                    "Unverified claims damage channel trust and violate factual integrity.",
                    "Rewrite or remove this claim using only verified_claims or limitations in the Evidence Graph.",
                    OwnerComponent.RESEARCH_AGENT,
                    scene_index=scene_idx,
                )
        if factual["unsupported_sentences"] or (quality is not None and not quality.approved and quality.fact_check_score < 8.0):
            if "unsupported_claim" not in critical:
                critical.append("unsupported_claim")
        if brief is None and quality is None:
            unavailable.append("evidence_verification_unavailable")

        overall = round(sum(scores[d] * w for d, w in DIMENSION_WEIGHTS.items()), 2)
        if "unsupported_claim" in critical:
            overall = min(overall, 4.5)
        elif "missing_narration" in critical:
            overall = min(overall, 5.0)
        elif opening_blank:
            overall = min(overall, 5.5)

        scene_evals = self._evaluate_scenes(report, weaknesses)
        priority = [
            w.weakness_id
            for w in sorted(
                weaknesses,
                key=lambda w: (
                    {WeaknessSeverity.CRITICAL: 0, WeaknessSeverity.MAJOR: 1, WeaknessSeverity.MINOR: 2}[w.severity],
                    -({"hook_strength": 3, "first_second_impact": 3, "retention_structure": 2, "visual_variation": 2, "audio_quality": 2}.get(w.dimension, 1)),
                ),
            )
        ][:6]
        actions = list(dict.fromkeys(w.recommended_correction for w in sorted(weaknesses, key=lambda w: priority.index(w.weakness_id) if w.weakness_id in priority else 99)))[:6]

        evaluation = CreativeEvaluation(
            video_id=report.video_id,
            evaluation_id=f"eval-{report.analysis_id[-8:]}-v{version}",
            version=version,
            overall_score=overall,
            dimension_scores=scores,
            dimension_sources=sources,
            strengths=strengths,
            weaknesses=weaknesses,
            critical_issues=list(dict.fromkeys(critical)),
            scene_evaluations=scene_evals,
            hook_evaluation={
                "score": scores["hook_strength"],
                "first_second_score": scores["first_second_impact"],
                "hook_text": hook_narration,
                "hook_words": hook_words,
                "opening_luma": report.opening_luma,
                "opening_black_seconds": opening_blank.duration_seconds if opening_blank else 0.0,
                "has_curiosity_gap": has_curiosity,
            },
            retention_risk_points=risks,
            audio_evaluation={
                "score": scores["audio_quality"],
                "narration_score": scores["narration_quality"],
                "status": audio.narration_status,
                "mean_volume_db": audio.mean_volume_db,
                "clipping_ratio": audio.clipping_ratio,
                "words_per_second": round(wps, 2),
                "detail": audio.details,
            },
            payoff_evaluation={
                "score": scores["payoff"],
                "closing_text": closing_text,
                "resolves_hook": has_takeaway,
                "cta_only": has_cta_only,
            },
            evidence_confidence=factual["confidence"],
            factual_integrity=factual,
            evaluation_method="deterministic_ffmpeg_pillow+rubric" + ("+vlm" if vlm_relevance else "+no_vlm_fallback"),
            capabilities_unavailable=list(dict.fromkeys(unavailable)),
            recommended_actions=actions,
            improvement_priority=priority,
            policy_outcome=CreativeOutcome.NEEDS_REVISION,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        evaluation.policy_outcome = evaluate_policy(evaluation, self.policy)
        return evaluation

    def _evaluate_scenes(self, report: VideoAnalysisReport, weaknesses: list[CreativeWeakness]) -> list[SceneEvaluation]:
        out: list[SceneEvaluation] = []
        for scene in report.scenes:
            score = 8.5
            issues: list[str] = []
            change = _clamp(10.0 * min(1.0, scene.mean_center_diff / 6.0))
            if scene.frozen_seconds >= 2.0:
                score -= 2.0
                issues.append(f"{scene.frozen_seconds:.2f}s static")
            if scene.is_repetitive_of:
                score -= 2.5
                issues.append(f"repeats scene(s) {scene.is_repetitive_of}")
            scene_ws = [w for w in weaknesses if w.scene_index == scene.scene_index]
            score -= sum(0.8 if w.severity == WeaknessSeverity.MAJOR else 0.4 for w in scene_ws if w.dimension in ("script_quality", "story_progression", "payoff"))
            if scene.duration_seconds > 12.0 and scene.beat_type == "hook":
                score -= 1.5
                issues.append("hook scene too long")
            out.append(
                SceneEvaluation(
                    scene_index=scene.scene_index,
                    beat_id=scene.beat_id,
                    start_seconds=scene.start_seconds,
                    end_seconds=scene.end_seconds,
                    score=_clamp(score),
                    visual_change_score=change,
                    issues=issues + [w.description[:90] for w in scene_ws[:2]],
                    notes=f"{scene.beat_type} | {scene.duration_seconds:.2f}s | center_diff={scene.mean_center_diff:.2f}",
                )
            )
        return out

    @staticmethod
    def _narration_repeats(report: VideoAnalysisReport, a: int, b: int) -> bool:
        if a >= len(report.scenes) or b >= len(report.scenes):
            return False
        ta = set(re.findall(r"[a-z0-9]+", report.scenes[a].narration.lower()))
        tb = set(re.findall(r"[a-z0-9]+", report.scenes[b].narration.lower()))
        if not ta or not tb:
            return False
        return len(ta & tb) / max(1, len(ta | tb)) > 0.55

    @staticmethod
    def _check_factual_integrity(narration: str, brief: ResearchBrief | None, quality: QualityReport | None) -> dict[str, Any]:
        unsupported: list[str] = []
        reason = ""
        confidence = 0.5
        support_rate = 1.0
        if quality is not None:
            unsupported = [c.sentence for c in quality.claim_checks if not c.supported]
            reason = quality.issues[0] if quality.issues else "QualityAgent claim check"
            if quality.evidence_metrics:
                support_rate = 1.0 - quality.evidence_metrics.unsupported_rate
            confidence = quality.fact_check_score / 10.0
        elif brief is not None:
            confidence = brief.confidence
            graph = EvidenceGraph.from_research_brief(brief)
            for sent in re.split(r"(?<=[.!?])\s+", narration.strip()):
                if len(sent.split()) < 4:
                    continue
                verdict = graph.verify_statement(sent)
                if not verdict.supported and "Numbers" in verdict.reason:
                    unsupported.append(sent)
                    reason = verdict.reason
        return {
            "verified": brief is not None or quality is not None,
            "support_rate": round(support_rate, 4),
            "unsupported_sentences": unsupported,
            "reason": reason,
            "confidence": round(confidence, 4),
        }

    @staticmethod
    def _load_model(path: Path, model_cls: type):
        if not path.exists():
            return None
        try:
            return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    @classmethod
    def _load_latest_quality(cls, run_dir: Path) -> QualityReport | None:
        candidates = sorted(run_dir.glob("quality_report_*.json"))
        for path in reversed(candidates):
            loaded = cls._load_model(path, QualityReport)
            if loaded is not None:
                return loaded
        return None
