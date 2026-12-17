import { useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api } from '../api/client';
import { ErrorState, JsonViewer, LoadingState, StatusBadge, VideoPlayer, type VideoPlayerHandle } from '../components';
import { ScoreBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import type { EvaluationDetail, EvaluationFinding, EvidenceObservation } from '../types';
import { formatSeconds, formatTimestamp, humanize } from '../utils/format';

const DIMENSION_ORDER = [
  'hook_strength', 'storytelling', 'narrative_coherence', 'emotional_engagement',
  'visual_relevance', 'visual_variety', 'pacing', 'narration_quality',
  'audio_quality', 'caption_quality', 'ending_effectiveness', 'factual_reliability',
];

const DETERMINISTIC_DIMS = new Set(['visual_variety', 'pacing', 'audio_quality', 'caption_quality', 'factual_reliability']);

export function EvaluationDetailPage() {
  const { reportId = '' } = useParams();
  const playerRef = useRef<VideoPlayerHandle>(null);
  const [showObservations, setShowObservations] = useState(false);
  const { data: ev, loading, error, refetch } = useResource<EvaluationDetail>(
    () => api.get(`/api/v1/evaluations/${encodeURIComponent(reportId)}`),
    [reportId],
  );

  if (loading && !ev) return <LoadingState label="Loading evaluation report…" />;
  if (error && !ev) return <ErrorState error={error} onRetry={refetch} />;
  if (!ev) return null;

  const { report, gate } = ev;
  const obsById = new Map<string, EvidenceObservation>(report.observations.map((o) => [o.observation_id, o]));
  const findingsByDim = new Map(report.findings.map((f) => [f.dimension, f]));
  const ts = report.track_scores;

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <Link to="/evaluations" className="muted" style={{ fontSize: 12 }}>← Evaluation Center</Link>
          <div className="row" style={{ marginTop: 4 }}>
            <h1 className="page-title">{ev.video_id}</h1>
            <StatusBadge status={ev.decision_state} />
            <StatusBadge status={ev.publish_status} />
          </div>
          <p className="page-description mono" style={{ fontSize: 12 }}>
            {ev.report_id} · schema {report.schema_version} · rubric {report.rubric_version} · profile {report.profile_id}
          </p>
        </div>
        <div className="page-actions">
          {ev.run_id && <Link className="btn" to={`/runs/${encodeURIComponent(ev.run_id)}`}>Open Run →</Link>}
          {ev.run_id && <Link className="btn" to={`/studio/${encodeURIComponent(`${ev.run_id}${ev.version > 1 ? `__v${ev.version}` : ''}`)}`}>Open in Studio →</Link>}
        </div>
      </div>

      <div className="grid grid-5">
        <TrackCard label="Creative quality" value={ts.creative_quality} hint="11 creative dimensions" />
        <TrackCard label="Factual integrity" value={ts.factual_integrity} hint="Independent EvidenceGraph check" />
        <TrackCard label="Technical correctness" value={ts.technical_correctness} hint="Signal & container checks" />
        <TrackCard label="Predicted potential" value={ts.predicted_audience_potential} hint="Editorial hypothesis — NOT virality" />
        <TrackCard label="Observed audience" value={ts.observed_audience_performance} hint="Real TikTok analytics only" />
      </div>

      <div className="grid grid-2">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Quality gate decision</h2>
            <StatusBadge status={gate?.decision_state || ev.decision_state} />
          </div>
          <div className="kv-grid">
            <span className="kv-key">Human review required</span><span className="kv-val">{gate?.requires_human_review ? 'Yes' : 'No'}</span>
            <span className="kv-key">Blocking failures</span><span className="kv-val">{gate?.blocking_failure_ids.join(', ') || 'None'}</span>
            <span className="kv-key">Evaluator</span><span className="kv-val">{report.evaluator.evaluator_id} ({report.evaluator.model_name})</span>
            <span className="kv-key">Created</span><span className="kv-val">{formatTimestamp(report.created_at)}</span>
            <span className="kv-key">Duration</span><span className="kv-val">{formatSeconds(report.duration_seconds)}</span>
          </div>
          {(gate?.reasons.length ?? 0) > 0 && (
            <ul className="list-clean" style={{ marginTop: 10 }}>
              {gate!.reasons.map((r) => <li key={r} className="list-item secondary" style={{ fontSize: 12 }}>{r}</li>)}
            </ul>
          )}
        </section>
        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Evaluator capabilities & limitations</h2>
          {report.capabilities_unavailable.length > 0 ? (
            <div className="alert alert-warning" style={{ marginBottom: 8 }}>
              Unavailable capabilities: <span className="mono">{report.capabilities_unavailable.join(', ')}</span>
            </div>
          ) : (
            <div className="alert alert-info" style={{ marginBottom: 8 }}>All optional capabilities were available for this run.</div>
          )}
          {report.missing_evidence.length > 0 && (
            <div className="secondary" style={{ fontSize: 12 }}>
              Missing observation kinds: <span className="mono">{report.missing_evidence.join(', ')}</span>
            </div>
          )}
          <p className="muted" style={{ fontSize: 11.5, marginBottom: 0 }}>
            Deterministic checks measure pixels, timing, and signal levels. Semantic judgments require a VLM/LLM and are tagged as model interpretations. This evaluator has not yet been calibrated against a human-labeled benchmark.
          </p>
        </section>
      </div>

      {report.critical_failures.length > 0 && (
        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10, color: 'var(--danger)' }}>Critical failures ({report.critical_failures.length})</h2>
          <div className="stack" style={{ gap: 8 }}>
            {report.critical_failures.map((cf) => (
              <div key={cf.failure_id} className="alert alert-danger">
                <div>
                  <div className="row">
                    <span className="mono">{cf.code}</span>
                    <span className="badge badge-danger">{cf.category}</span>
                    <span className="badge badge-neutral">verified by {cf.verified_by}</span>
                    {cf.blocks_automatically && <span className="badge badge-danger">Auto-blocking</span>}
                  </div>
                  <div style={{ marginTop: 4 }}>{cf.description}</div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 4 }}>Evidence: {cf.observation_ids.join(', ')}</div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="grid grid-2">
        <section className="stack">
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title" style={{ fontSize: 15 }}>12 Creative & Reliability Dimensions</h2>
            <span className="muted" style={{ fontSize: 11 }}>Click a timestamp to jump in the player</span>
          </div>
          {DIMENSION_ORDER.map((dim, idx) => {
            const finding = findingsByDim.get(dim);
            if (!finding) return null;
            return (
              <DimensionCard
                key={dim}
                index={idx + 1}
                finding={finding}
                isDeterministic={DETERMINISTIC_DIMS.has(dim)}
                obsById={obsById}
                onSeek={(sec) => playerRef.current?.seekTo(sec)}
              />
            );
          })}
        </section>

        <section className="stack">
          <div className="card" style={{ position: 'sticky', top: 'calc(var(--header-height) + 16px)' }}>
            <h2 className="card-title" style={{ marginBottom: 10 }}>Video timestamp inspector</h2>
            <VideoPlayer ref={playerRef} src={ev.video_stream_url} compact />
            <div className="row-between" style={{ marginTop: 12 }}>
              <span className="field-label">Evidence observations ({report.observations.length})</span>
              <button className="btn btn-sm btn-ghost" onClick={() => setShowObservations((v) => !v)}>
                {showObservations ? 'Hide' : 'Show all'}
              </button>
            </div>
            {showObservations && (
              <div style={{ maxHeight: 420, overflowY: 'auto', marginTop: 8 }}>
                <JsonViewer value={report.observations} />
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

function TrackCard({ label, value, hint }: { label: string; value: number | null | undefined; hint: string }) {
  return (
    <div className="card">
      <div className="stat-value">{value === null || value === undefined ? 'N/A' : value.toFixed(2)}</div>
      <div className="stat-label">{label}</div>
      <div className="stat-hint">{hint}</div>
    </div>
  );
}

function DimensionCard({
  index,
  finding,
  isDeterministic,
  obsById,
  onSeek,
}: {
  index: number;
  finding: EvaluationFinding;
  isDeterministic: boolean;
  obsById: Map<string, EvidenceObservation>;
  onSeek: (sec: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const evaluated = finding.state === 'evaluated';
  return (
    <div className="card" style={{ padding: 14 }}>
      <div className="row-between">
        <div className="row">
          <span className="mono muted">{String(index).padStart(2, '0')}</span>
          <h3 className="card-title" style={{ margin: 0, fontSize: 14 }}>{humanize(finding.dimension)}</h3>
          <span className={`badge ${isDeterministic ? 'badge-info' : 'badge-accent'}`}>
            {isDeterministic ? 'Deterministic' : 'Semantic / heuristic'}
          </span>
        </div>
        <div className="row">
          {evaluated ? <ScoreBadge score={finding.score} /> : <span className="badge badge-neutral">N/A (no score)</span>}
          <StatusBadge status={finding.state} />
        </div>
      </div>

      <p className="secondary" style={{ margin: '8px 0 6px', fontSize: 12.5 }}>
        {evaluated ? finding.explanation : finding.abstention_reason}
      </p>

      <div className="row muted" style={{ fontSize: 11 }}>
        <span>Confidence: {(finding.confidence * 100).toFixed(0)}%</span>
        <span>· Source: {humanize(finding.source)}</span>
        <span>· Observations: {finding.observation_ids.length}</span>
        <button className="btn btn-sm btn-ghost" onClick={() => setOpen((v) => !v)}>
          {open ? 'Hide evidence' : 'Inspect evidence & weaknesses'}
        </button>
      </div>

      {finding.limitations.length > 0 && (
        <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>
          Limitations: {finding.limitations.join(' ')}
        </div>
      )}

      {finding.weaknesses.length > 0 && (
        <div className="stack" style={{ gap: 6, marginTop: 10 }}>
          {finding.weaknesses.map((w: any) => (
            <div key={w.weakness_id} className="list-item">
              <div className="row-between">
                <div className="row">
                  <span className={`badge ${w.severity === 'critical' || w.severity === 'major' ? 'badge-danger' : 'badge-warning'}`}>{w.severity}</span>
                  <span className="badge badge-neutral">{humanize(w.owner_component)}</span>
                </div>
                {w.start_seconds !== null && w.start_seconds !== undefined && (
                  <button className="btn btn-sm" onClick={() => onSeek(w.start_seconds)}>
                    ▶ {formatSeconds(w.start_seconds)}{w.end_seconds !== null && w.end_seconds !== undefined ? `–${formatSeconds(w.end_seconds)}` : ''}
                  </button>
                )}
              </div>
              <div style={{ marginTop: 6, fontSize: 12.5 }}>{w.description}</div>
              <div className="secondary" style={{ fontSize: 12, marginTop: 4 }}>Fix: {w.recommended_correction}</div>
            </div>
          ))}
        </div>
      )}

      {finding.recommended_corrections.length > 0 && (
        <div style={{ marginTop: 8 }}>
          <div className="field-label">Recommended corrections</div>
          <ul style={{ margin: '4px 0 0', paddingLeft: 18 }} className="secondary">
            {finding.recommended_corrections.map((c) => <li key={c} style={{ fontSize: 12 }}>{c}</li>)}
          </ul>
        </div>
      )}

      {open && (
        <div className="stack" style={{ gap: 6, marginTop: 10, borderTop: '1px solid var(--border)', paddingTop: 10 }}>
          <div className="field-label">Supporting EvidenceObservations</div>
          {finding.observation_ids.map((oid) => {
            const obs = obsById.get(oid);
            if (!obs) return <div key={oid} className="muted">Unknown observation {oid}</div>;
            return (
              <div key={oid} className="list-item">
                <div className="row-between">
                  <span className="mono" style={{ fontSize: 11 }}>{obs.observation_id}</span>
                  <span className={`badge ${obs.source === 'deterministic_measurement' ? 'badge-info' : 'badge-accent'}`}>{obs.method}</span>
                </div>
                <div className="kv-grid" style={{ marginTop: 6, fontSize: 12 }}>
                  <span className="kv-key">Metric / value</span><span className="kv-val mono">{obs.metric} = {String(obs.value)} {obs.unit || ''}</span>
                  <span className="kv-key">Window</span><span className="kv-val">{formatSeconds(obs.start_seconds)} → {formatSeconds(obs.end_seconds)}</span>
                  <span className="kv-key">Producer</span><span className="kv-val">{obs.producer} (conf {obs.confidence})</span>
                </div>
                {obs.detail && <div className="muted" style={{ fontSize: 11.5, marginTop: 4 }}>{obs.detail}</div>}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
