import re
from dataclasses import dataclass, field

from app.agent.creative.context_builder import EvaluationBundle
from app.agent.creative.contracts import (
    EvidenceObservation,
    MeasurementMethod as M,
    ObservationKind as K,
    ObservationSource,
)
from app.agent.evidence_graph import EvidenceGraph
from app.schemas import StatementVerification


@dataclass
class EvidenceBundle:
    observations: list[EvidenceObservation] = field(default_factory=list)
    fact_verdicts: list[tuple[str, StatementVerification]] = field(default_factory=list)
    by_id: dict[str, EvidenceObservation] = field(default_factory=dict)

    def add(self, obs: EvidenceObservation) -> EvidenceObservation:
        if obs.observation_id in self.by_id:
            raise ValueError(f"Duplicate observation_id {obs.observation_id}")
        self.observations.append(obs)
        self.by_id[obs.observation_id] = obs
        return obs

    def ids_for_scene(self, scene_index: int | None, kinds: set[K] | None = None) -> list[str]:
        out: list[str] = []
        for obs in self.observations:
            if kinds is not None and obs.kind not in kinds:
                continue
            if scene_index is None or obs.scene_index in (None, scene_index):
                out.append(obs.observation_id)
        return out

    def ids_in_window(
        self, start: float | None, end: float | None, scene_index: int | None, kinds: set[K] | None = None
    ) -> list[str]:
        matched: list[str] = []
        for obs in self.observations:
            if kinds is not None and obs.kind not in kinds:
                continue
            if scene_index is not None and obs.scene_index not in (None, scene_index):
                continue
            if start is not None and end is not None:
                obs_end = obs.end_seconds if obs.end_seconds is not None else obs.start_seconds
                if obs_end < start or obs.start_seconds > end:
                    continue
            matched.append(obs.observation_id)
        if not matched:
            matched = self.ids_for_scene(scene_index, kinds)
        return list(dict.fromkeys(matched))[:12]


def build_evidence_observations(bundle: EvaluationBundle) -> EvidenceBundle:
    a = bundle.analysis
    dur = max(0.05, a.duration_seconds)
    sha = a.sha256
    vid = a.video_id
    ev = EvidenceBundle()

    def clamp(t: float) -> float:
        return round(max(0.0, min(dur, t)), 3)

    def add(
        oid: str,
        kind: K,
        method: M,
        source: ObservationSource,
        start: float,
        end: float | None,
        metric: str,
        value: float | int | str | bool,
        *,
        scene: int | None = None,
        unit: str | None = None,
        detail: str = "",
        producer: str = "VideoAnalyzer/3.1.0",
        confidence: float = 1.0,
    ) -> EvidenceObservation:
        return ev.add(
            EvidenceObservation(
                observation_id=oid,
                source=source,
                method=method,
                kind=kind,
                video_id=vid,
                artifact_sha256=sha,
                start_seconds=clamp(start),
                end_seconds=clamp(end) if end is not None else None,
                scene_index=scene,
                metric=metric,
                value=value,
                unit=unit,
                detail=detail[:1000],
                producer=producer,
                confidence=confidence,
            )
        )

    add(
        "obs_meta_01", K.VIDEO_METADATA, M.FFMPEG_PROBE, ObservationSource.DETERMINISTIC, 0.0, dur,
        "container", f"{a.width}x{a.height}@{a.fps:.2f}fps {a.video_codec}",
        detail=f"duration={dur:.3f}s size={a.file_size_bytes}B sha256={sha[:16]}",
    )
    for scene in a.scenes:
        add(
            f"obs_scene_{scene.scene_index:02d}", K.SCENE_BOUNDARY, M.PILLOW_ROI_DIFF, ObservationSource.DETERMINISTIC,
            scene.start_seconds, scene.end_seconds, "scene_segment", scene.beat_type,
            scene=scene.scene_index,
            detail=f"duration={scene.duration_seconds:.2f}s mean_center_diff={scene.mean_center_diff:.3f} narration={scene.narration[:120]}",
        )
        if scene.sharpness_score is not None:
            add(
                f"obs_sharp_{scene.scene_index:02d}", K.FRAME_SAMPLE, M.PILLOW_FRAME_HASH, ObservationSource.DETERMINISTIC,
                scene.start_seconds, scene.end_seconds, "edge_sharpness", scene.sharpness_score,
                scene=scene.scene_index, detail="FIND_EDGES mean on 180x320 keyframe",
            )
    for i, fr in enumerate(a.frozen_intervals):
        add(
            f"obs_frozen_{i:02d}", K.MOTION, M.PILLOW_ROI_DIFF, ObservationSource.DETERMINISTIC,
            fr.start_seconds, fr.end_seconds, "frozen_seconds", fr.duration_seconds, scene=fr.scene_index, unit="s",
            detail="Center-ROI mean absolute pixel difference <= static_diff_threshold",
        )
    for i, bl in enumerate(a.blank_intervals):
        add(
            f"obs_blank_{i:02d}", K.FRAME_SAMPLE, M.PILLOW_ROI_DIFF, ObservationSource.DETERMINISTIC,
            bl.start_seconds, bl.end_seconds, f"{bl.kind}_seconds", bl.duration_seconds, unit="s",
            detail=f"Detected {bl.kind} interval",
        )
    for pair in a.repeated_scenes:
        sb = next((s for s in a.scenes if s.scene_index == pair.scene_b), None)
        add(
            f"obs_repeat_{pair.scene_a:02d}_{pair.scene_b:02d}", K.VISUAL_REPETITION, M.PILLOW_FRAME_HASH,
            ObservationSource.DETERMINISTIC,
            sb.start_seconds if sb else 0.0, sb.end_seconds if sb else dur, "scene_similarity", pair.similarity,
            scene=pair.scene_b, detail=f"Scene {pair.scene_b} visually similar to scene {pair.scene_a}",
        )
    if a.opening_luma is not None:
        add(
            "obs_open_luma", K.FRAME_SAMPLE, M.PILLOW_ROI_DIFF, ObservationSource.DETERMINISTIC,
            0.0, min(1.0, dur), "opening_luma", a.opening_luma, scene=0, unit="0-255",
        )
    if a.opening_center_diff is not None:
        add(
            "obs_open_diff", K.MOTION, M.PILLOW_ROI_DIFF, ObservationSource.DETERMINISTIC,
            0.0, min(1.0, dur), "opening_center_diff", a.opening_center_diff, scene=0,
        )

    au = a.audio
    add(
        "obs_aud_stream", K.AUDIO_SIGNAL, M.FFMPEG_PROBE, ObservationSource.DETERMINISTIC, 0.0, dur,
        "audio_stream_present", au.has_audio_stream, detail=au.narration_status,
    )
    if au.has_audio_stream:
        add(
            "obs_aud_level", K.AUDIO_SIGNAL, M.FFMPEG_AUDIO_SIGNAL, ObservationSource.DETERMINISTIC, 0.0, dur,
            "mean_volume_db", au.mean_volume_db if au.mean_volume_db is not None else -91.0, unit="dB",
            detail=f"max_volume_db={au.max_volume_db}",
        )
        add(
            "obs_aud_clip", K.AUDIO_SIGNAL, M.WAV_SIGNAL, ObservationSource.DETERMINISTIC, 0.0, dur,
            "clipping_ratio", au.clipping_ratio, confidence=0.95,
        )
        add(
            "obs_aud_speech", K.AUDIO_SIGNAL, M.WAV_SIGNAL, ObservationSource.DETERMINISTIC, 0.0, dur,
            "speech_band_modulation", bool(au.speech_detected), confidence=0.9,
            detail=f"narration_status={au.narration_status} band_ratio={au.speech_band_ratio} modulation={au.envelope_modulation}",
        )
        for i, (s, e) in enumerate(au.silence_intervals):
            add(
                f"obs_sil_{i:02d}", K.AUDIO_SIGNAL, M.FFMPEG_AUDIO_SIGNAL, ObservationSource.DETERMINISTIC,
                s, e, "silence_seconds", round(max(0.0, e - s), 3), unit="s",
            )

    if a.transcript is not None:
        tr = a.transcript
        add(
            "obs_asr_full", K.SPEECH_TRANSCRIPT, M.ASR_TRANSCRIPTION, ObservationSource.MODEL, 0.0, dur,
            "transcript_words", len(tr.text.split()), producer=tr.provider,
            detail=tr.text[:900] or "(empty transcript)", confidence=0.8,
        )
        for i, seg in enumerate(tr.segments):
            scene_idx = next((s.scene_index for s in a.scenes if s.start_seconds <= seg.start_seconds < s.end_seconds), None)
            add(
                f"obs_asr_{i:03d}", K.SPEECH_TRANSCRIPT, M.ASR_TRANSCRIPTION, ObservationSource.MODEL,
                seg.start_seconds, seg.end_seconds, "transcript_segment", seg.text[:200],
                scene=scene_idx, producer=tr.provider, confidence=seg.confidence if seg.confidence is not None else 0.75,
            )
        if tr.dropped_segments:
            add(
                "obs_asr_dropped", K.SPEECH_TRANSCRIPT, M.ASR_TRANSCRIPTION, ObservationSource.MODEL, 0.0, dur,
                "dropped_invalid_segments", tr.dropped_segments, producer=tr.provider,
                detail="Segments with out-of-range or inverted timestamps were discarded", confidence=1.0,
            )

    for cap in a.captions:
        add(
            f"obs_cap_{cap.scene_index:02d}", K.CAPTION_LAYOUT, M.RULE_BASED_LAYOUT, ObservationSource.DETERMINISTIC,
            cap.start_seconds, cap.end_seconds, "caption_chars_per_second", cap.chars_per_second or 0.0,
            scene=cap.scene_index, unit="chars/s",
            detail=(
                f"words={cap.word_count} wpm={cap.words_per_minute} safe_zone_ok={cap.safe_zone_ok} "
                f"({cap.safe_zone_source}) issues={cap.issues}"
            ),
            confidence=0.95 if cap.safe_zone_source == "rendered_overlay_png" else 0.85,
        )
        if cap.transcript_overlap is not None:
            add(
                f"obs_sync_{cap.scene_index:02d}", K.AUDIO_VISUAL_SYNC, M.RULE_BASED_LAYOUT, ObservationSource.DETERMINISTIC,
                cap.start_seconds, cap.end_seconds, "caption_transcript_token_overlap", cap.transcript_overlap,
                scene=cap.scene_index, detail="Lexical overlap between caption and ASR transcript in scene window",
                confidence=0.85,
            )

    for i, interp in enumerate(a.frame_interpretations):
        add(
            f"obs_vlm_{i:02d}", K.VISUAL_SEMANTICS, M.VLM_FRAME_INSPECTION, ObservationSource.MODEL,
            interp.timestamp, min(dur, interp.timestamp + 0.5), "scene_relevance_score",
            interp.scene_relevance_score if interp.scene_relevance_score is not None else "unscored",
            scene=interp.scene_index, producer=interp.model_name,
            detail=f"{interp.description} | tone={interp.emotional_tone}", confidence=0.7,
        )

    if bundle.quality is not None and bundle.quality.claim_checks:
        for i, check in enumerate(bundle.quality.claim_checks):
            scene_idx = next((s.scene_index for s in a.scenes if check.sentence[:40] in s.narration), None)
            obs = add(
                f"obs_fact_{i:03d}", K.FACTUAL_VERIFICATION, M.EVIDENCE_GRAPH, ObservationSource.DETERMINISTIC,
                0.0, dur, "statement_supported", check.supported, scene=scene_idx, producer="QualityAgent/EvidenceGraph",
                detail=f"{check.sentence[:200]} | {check.note[:300]}", confidence=0.95,
            )
            if not check.supported and bundle.brief is not None:
                beat_type = a.scenes[scene_idx].beat_type if scene_idx is not None and scene_idx < len(a.scenes) else None
                verdict = EvidenceGraph.from_research_brief(bundle.brief).verify_statement(
                    check.sentence, beat_type=beat_type
                )
                ev.fact_verdicts.append((obs.observation_id, verdict))
    elif bundle.brief is not None and bundle.context.script_text:
        graph = EvidenceGraph.from_research_brief(bundle.brief)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", bundle.context.script_text.strip()) if s.strip()]
        for i, sent in enumerate(sentences[:40]):
            beat_type = next((s.beat_type for s in a.scenes if sent[:40] in s.narration), None)
            verdict = graph.verify_statement(sent, beat_type=beat_type)
            scene_idx = next((s.scene_index for s in a.scenes if sent[:40] in s.narration), None)
            obs = add(
                f"obs_fact_{i:03d}", K.FACTUAL_VERIFICATION, M.EVIDENCE_GRAPH, ObservationSource.DETERMINISTIC,
                0.0, dur, "statement_supported", verdict.supported, scene=scene_idx, producer="EvidenceGraph",
                detail=f"{sent[:200]} | {verdict.reason[:300]}", confidence=0.95,
            )
            if not verdict.supported:
                ev.fact_verdicts.append((obs.observation_id, verdict))

    return ev
