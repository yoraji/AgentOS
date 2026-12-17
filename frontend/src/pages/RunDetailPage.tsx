import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api, fetchMediaBlob, streamRunEvents, type StreamStatus } from '../api/client';
import { ErrorState, LoadingState, StatusBadge } from '../components';
import { ConfirmDialog } from '../components/Modal';
import { EventTimeline } from '../components/EventTimeline';
import { AuthenticatedImage, VideoPlayer } from '../components/Media';
import { ScoreBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import type { RunDetail, RunEvent } from '../types';
import { formatBytes, formatDurationMs, formatTimestamp, humanize } from '../utils/format';

const TABS = ['Overview', 'Agent Timeline', 'Research & Script', 'Quality Gate', 'Video & Scenes', 'Evaluation', 'Revisions & Approvals', 'Artifacts'] as const;

export function RunDetailPage() {
  const { runId = '' } = useParams();
  const encoded = encodeURIComponent(runId);
  const [tab, setTab] = useState<(typeof TABS)[number]>('Overview');
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [streamStatus, setStreamStatus] = useState<StreamStatus>('stopped');
  const [agentFilter, setAgentFilter] = useState('');
  const [cancelOpen, setCancelOpen] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const seenSeqs = useRef<Set<number>>(new Set());

  const { data: run, loading, error, refetch } = useResource<RunDetail>(
    () => api.get(`/api/v1/runs/${encoded}`),
    [encoded],
    5000,
  );

  useEffect(() => {
    let cancelled = false;
    seenSeqs.current = new Set();
    setEvents([]);
    void api.get<RunEvent[]>(`/api/v1/runs/${encoded}/events?limit=2000`).then((initial) => {
      if (cancelled) return;
      initial.forEach((e) => seenSeqs.current.add(e.seq));
      setEvents(initial);
    }).catch(() => undefined);

    const controller = new AbortController();
    void streamRunEvents(runId, {
      signal: controller.signal,
      onStatus: setStreamStatus,
      onEvent: (ev) => {
        if (seenSeqs.current.has(ev.seq)) return;
        seenSeqs.current.add(ev.seq);
        setEvents((prev) => [...prev, ev].sort((a, b) => a.seq - b.seq));
        if (
          ev.event_type === 'run.stage_started' ||
          ev.event_type === 'run.stage_completed' ||
          ev.event_type.startsWith('approval.') ||
          ev.event_type.startsWith('evaluation.') ||
          ['run.completed', 'run.failed', 'run.cancelled', 'run.cancel_requested'].includes(ev.event_type)
        ) {
          void refetch();
        }
      },
    }).catch(() => undefined);

    return () => {
      cancelled = true;
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [encoded]);

  const agents = useMemo(() => {
    const set = new Set<string>();
    events.forEach((e) => e.agent_id && set.add(e.agent_id));
    return Array.from(set).sort();
  }, [events]);

  if (loading && !run) return <LoadingState label="Loading run inspector…" />;
  if (error && !run) return <ErrorState error={error} onRetry={refetch} />;
  if (!run) return null;

  const isActive = ['created', 'queued', 'running', 'cancelling'].includes(run.status);
  const latestQuality = run.quality_reports[run.quality_reports.length - 1];
  const latestEval = run.evaluations[run.evaluations.length - 1];

  const requestCancel = async () => {
    setActionBusy(true);
    setActionError(null);
    try {
      await api.post(`/api/v1/runs/${encoded}/cancel`);
      setCancelOpen(false);
      await refetch();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Cancellation failed');
    } finally {
      setActionBusy(false);
    }
  };

  const triggerEvaluation = async () => {
    setActionBusy(true);
    setActionError(null);
    try {
      await api.post(`/api/v1/runs/${encoded}/evaluate`);
      await refetch();
      setTab('Evaluation');
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Evaluation failed');
    } finally {
      setActionBusy(false);
    }
  };

  const filteredEvents = agentFilter ? events.filter((e) => e.agent_id === agentFilter) : events;

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="row" style={{ marginBottom: 4 }}>
            <Link to="/runs" className="muted" style={{ fontSize: 12 }}>← Runs</Link>
            <StatusBadge status={run.status} pulse={run.status === 'running'} />
            {isActive && (
              <span className="badge badge-info">
                SSE: {streamStatus}
              </span>
            )}
          </div>
          <h1 className="page-title">{run.topic}</h1>
          <p className="page-description mono" style={{ fontSize: 12 }}>{run.run_id}</p>
        </div>
        <div className="page-actions">
          {run.has_video && (
            <button className="btn" onClick={triggerEvaluation} disabled={actionBusy || isActive}>
              Run Evaluation
            </button>
          )}
          {run.pending_approval_id && (
            <Link className="btn btn-primary" to="/approvals">
              Review Approval →
            </Link>
          )}
          {run.lifecycle.permitted_transitions.includes('cancelling') && (
            <button className="btn btn-danger" onClick={() => setCancelOpen(true)} disabled={actionBusy}>
              Cancel Run
            </button>
          )}
        </div>
      </div>

      {actionError && <div className="alert alert-danger">{actionError}</div>}
      {run.status === 'cancelling' && (
        <div className="alert alert-warning">
          Cancellation requested. AgentOS will stop cooperatively after the current tool call or stage finishes — the run is not marked cancelled until the worker confirms.
        </div>
      )}
      {run.error && <div className="alert alert-danger"><span className="mono">{run.error}</span></div>}

      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t}
            role="tab"
            aria-selected={tab === t}
            className={`tab-btn${tab === t ? ' active' : ''}`}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </div>

      {tab === 'Overview' && (
        <div className="grid grid-2">
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 12 }}>Execution summary</h2>
            <div className="kv-grid">
              <span className="kv-key">Status</span><span className="kv-val"><StatusBadge status={run.status} /></span>
              <span className="kv-key">Execution type</span><span className="kv-val">{humanize(run.execution_type)}</span>
              <span className="kv-key">Created</span><span className="kv-val">{formatTimestamp(run.created_at)}</span>
              <span className="kv-key">Started</span><span className="kv-val">{formatTimestamp(run.started_at)}</span>
              <span className="kv-key">Completed</span><span className="kv-val">{formatTimestamp(run.completed_at)}</span>
              <span className="kv-key">Duration</span><span className="kv-val">{formatDurationMs(run.duration_ms)}</span>
              <span className="kv-key">Current stage</span><span className="kv-val">{humanize(run.current_stage)}</span>
              <span className="kv-key">Agents involved</span><span className="kv-val">{run.agents_involved.join(', ') || '—'}</span>
              <span className="kv-key">Publish status</span><span className="kv-val">{run.publish_status ? <StatusBadge status={run.publish_status} /> : '—'}</span>
              <span className="kv-key">Events / Tool calls</span><span className="kv-val">{run.statistics.event_count} / {run.statistics.react_steps} ({run.statistics.tool_failures} failed)</span>
            </div>
          </div>
          <div className="stack">
            <div className="card">
              <h2 className="card-title" style={{ marginBottom: 12 }}>Pre-production quality gate</h2>
              {latestQuality ? (
                <div className="kv-grid">
                  <span className="kv-key">Decision</span><span className="kv-val"><StatusBadge status={latestQuality.approved ? 'approved' : latestQuality.draft ? 'draft' : 'blocked'} label={latestQuality.approved ? 'Approved' : latestQuality.draft ? 'Draft' : 'Blocked'} /></span>
                  <span className="kv-key">Fact check</span><span className="kv-val"><ScoreBadge score={latestQuality.fact_check_score} /></span>
                  <span className="kv-key">Originality</span><span className="kv-val"><ScoreBadge score={latestQuality.originality_score} /></span>
                  <span className="kv-key">Script score</span><span className="kv-val"><ScoreBadge score={latestQuality.script_score} /></span>
                  <span className="kv-key">Duplicate of</span><span className="kv-val mono">{latestQuality.duplicate_of || 'None'}</span>
                </div>
              ) : <div className="muted">No quality report recorded.</div>}
            </div>
            {run.audience && (
              <div className="card">
                <h2 className="card-title" style={{ marginBottom: 12 }}>Audience hypothesis (not a virality prediction)</h2>
                <div className="kv-grid">
                  <span className="kv-key">Pillar</span><span className="kv-val">{humanize(run.audience.content_pillar)}</span>
                  <span className="kv-key">Audience score</span><span className="kv-val"><ScoreBadge score={run.audience.audience_score} /></span>
                  <span className="kv-key">Evidence score</span><span className="kv-val"><ScoreBadge score={run.audience.evidence_score} /></span>
                  <span className="kv-key">Evidence gap</span><span className="kv-val">{run.audience.evidence_gap ? <StatusBadge status="warning" label="Yes — claims restricted to verified sources" /> : 'No'}</span>
                </div>
              </div>
            )}
          </div>
          {(run.warnings.length > 0 || run.errors.length > 0) && (
            <div className="card span-2">
              <h2 className="card-title" style={{ marginBottom: 10 }}>Errors & warnings</h2>
              {run.errors.map((e, idx) => (
                <div key={idx} className="alert alert-danger" style={{ marginBottom: 6 }}>
                  <span className="mono">{String(e.data?.error || JSON.stringify(e.data))}</span>
                </div>
              ))}
              {run.warnings.map((w, idx) => (
                <div key={idx} className="alert alert-warning" style={{ marginBottom: 6 }}>{w}</div>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === 'Agent Timeline' && (
        <div className="stack">
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <span className="secondary">Filter by agent:</span>
            <select className="select" value={agentFilter} onChange={(e) => setAgentFilter(e.target.value)} aria-label="Filter events by agent">
              <option value="">All agents ({events.length} events)</option>
              {agents.map((a) => <option key={a} value={a}>{a}</option>)}
            </select>
          </div>
          <EventTimeline events={filteredEvents} />
        </div>
      )}

      {tab === 'Research & Script' && (
        <div className="grid grid-2">
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">Research brief</h2>
              {run.research && <Link className="btn btn-sm btn-ghost" to={`/research/${encoded}`}>Evidence trace →</Link>}
            </div>
            {run.research ? (
              <div className="stack" style={{ gap: 10 }}>
                <div className="table-primary">{run.research.title}</div>
                <p className="secondary" style={{ margin: 0 }}>{run.research.summary}</p>
                <div className="kv-grid">
                  <span className="kv-key">Confidence</span><span className="kv-val">{run.research.confidence ?? '—'}</span>
                  <span className="kv-key">Sources</span><span className="kv-val">{run.research.sources?.length ?? 0}</span>
                  <span className="kv-key">Verified claims</span><span className="kv-val">{run.research.verified_claims?.length ?? 0}</span>
                </div>
                <div>
                  <div className="field-label">Sources</div>
                  <ul className="list-clean" style={{ marginTop: 6 }}>
                    {(run.research.sources || []).map((s: any) => (
                      <li key={s.url} className="list-item">
                        <a href={s.url} target="_blank" rel="noreferrer" style={{ color: 'var(--info)', fontSize: 12.5 }}>{s.title}</a>
                        <div className="muted" style={{ fontSize: 11 }}>{s.published || 'n.d.'} · relevance {s.relevance}</div>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            ) : <div className="muted">No research brief (legacy or direct generation run).</div>}
          </div>
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 12 }}>Script beats ({run.script?.beats?.length ?? 0})</h2>
            <div className="stack" style={{ gap: 10 }}>
              {(run.script?.beats || []).map((beat: any, idx: number) => (
                <div key={idx} className="list-item">
                  <div className="row-between">
                    <span className="badge badge-accent">Beat {idx + 1} · {humanize(beat.beat_type)}</span>
                    <span className="muted" style={{ fontSize: 11 }}>{beat.duration_seconds}s</span>
                  </div>
                  <p style={{ margin: '8px 0 4px' }}>{beat.narration}</p>
                  <div className="secondary" style={{ fontSize: 12 }}>Caption: {beat.caption}</div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>Visual: {beat.visual_prompt}</div>
                </div>
              ))}
              {!run.script?.beats?.length && <div className="muted">No script beats available.</div>}
            </div>
          </div>
        </div>
      )}

      {tab === 'Quality Gate' && (
        <div className="stack">
          {run.quality_reports.length === 0 && <div className="card muted">No quality reports recorded for this run.</div>}
          {run.quality_reports.map((qr, idx) => (
            <div className="card" key={idx}>
              <div className="card-header">
                <h2 className="card-title">Attempt {idx + 1} · {qr.file}</h2>
                <StatusBadge status={qr.approved ? 'approved' : qr.draft ? 'draft' : 'blocked'} label={qr.approved ? 'Approved' : qr.draft ? 'Draft' : 'Blocked'} />
              </div>
              <div className="row" style={{ marginBottom: 10 }}>
                <span>Fact: <ScoreBadge score={qr.fact_check_score} /></span>
                <span>Originality: <ScoreBadge score={qr.originality_score} /></span>
                <span>Script: <ScoreBadge score={qr.script_score} /></span>
              </div>
              {(qr.claim_checks || []).length > 0 && (
                <div className="table-wrap">
                  <table className="table">
                    <thead><tr><th>Statement</th><th>Supported</th><th>Source</th><th>Note</th></tr></thead>
                    <tbody>
                      {qr.claim_checks.map((c: any, i: number) => (
                        <tr key={i}>
                          <td>{c.sentence}</td>
                          <td><StatusBadge status={c.supported ? 'approved' : 'blocked'} label={c.supported ? 'Yes' : 'No'} /></td>
                          <td className="mono" style={{ fontSize: 11 }}>{c.matched_source_url || '—'}</td>
                          <td>{c.note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {tab === 'Video & Scenes' && (
        <div className="grid grid-2">
          <div className="stack">
            {run.has_video && run.video_id ? (
              <>
                <VideoPlayer src={`/api/v1/artifacts/${run.run_id}/final.mp4`} downloadName={`${run.run_id}.mp4`} />
                <Link className="btn" to={`/studio/${encodeURIComponent(run.video_id)}`}>Open in Creative Studio →</Link>
              </>
            ) : (
              <div className="card muted">No video was rendered for this run.</div>
            )}
          </div>
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 12 }}>Production details</h2>
            {run.production ? (
              <div className="kv-grid">
                <span className="kv-key">Image provider</span><span className="kv-val">{run.production.image_provider || '—'}</span>
                <span className="kv-key">TTS provider</span><span className="kv-val">{run.production.tts_provider || '—'}</span>
                <span className="kv-key">Poster</span>
                <span className="kv-val" style={{ maxWidth: 220 }}>
                  <AuthenticatedImage src={`/api/v1/artifacts/${run.run_id}/tiktok_lesson.png`} alt="Rendered poster" />
                </span>
                <span className="kv-key">Poster checks</span>
                <span className="kv-val">
                  {(run.production.quality_checks || []).map((c: any) => (
                    <div key={c.name} className="row" style={{ marginBottom: 4 }}>
                      <StatusBadge status={c.passed ? 'approved' : 'failed'} label={c.passed ? 'PASS' : 'FAIL'} />
                      <span className="secondary" style={{ fontSize: 12 }}>{c.name}</span>
                    </div>
                  ))}
                </span>
              </div>
            ) : <div className="muted">Production did not run.</div>}
          </div>
        </div>
      )}

      {tab === 'Evaluation' && (
        <div className="stack">
          {run.evaluations.length === 0 ? (
            <div className="card">
              <p className="secondary">No post-render evaluation has been run yet. Semantic dimensions abstain without a VLM/ASR backend.</p>
              {run.has_video && <button className="btn btn-primary" onClick={triggerEvaluation} disabled={actionBusy}>Evaluate rendered video</button>}
            </div>
          ) : (
            run.evaluations.map((ev) => (
              <div className="card" key={ev.summary.report_id}>
                <div className="card-header">
                  <div>
                    <h2 className="card-title">{ev.summary.report_id}</h2>
                    <div className="muted" style={{ fontSize: 11 }}>{formatTimestamp(ev.summary.created_at)} · v{ev.summary.version}</div>
                  </div>
                  <StatusBadge status={ev.summary.decision_state} />
                </div>
                <div className="grid grid-4" style={{ marginBottom: 12 }}>
                  <TrackScore label="Creative quality" value={ev.summary.creative_score} />
                  <TrackScore label="Factual integrity" value={ev.summary.factual_score} />
                  <TrackScore label="Technical correctness" value={ev.summary.technical_score} />
                  <TrackScore label="Predicted audience (hypothesis)" value={ev.track_scores?.predicted_audience_potential} />
                </div>
                {ev.gate?.reasons?.length > 0 && (
                  <ul className="list-clean" style={{ marginBottom: 12 }}>
                    {ev.gate.reasons.map((r: string) => <li key={r} className="list-item secondary">{r}</li>)}
                  </ul>
                )}
                <Link className="btn btn-primary" to={`/evaluations/${encodeURIComponent(ev.summary.report_id)}`}>
                  Open full 12-dimension report & timestamped weaknesses →
                </Link>
              </div>
            ))
          )}
        </div>
      )}

      {tab === 'Revisions & Approvals' && (
        <div className="grid grid-2">
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">Revision history</h2>
              {run.has_video && <Link className="btn btn-sm" to="/improvements">Improvement Center →</Link>}
            </div>
            {run.revisions.length === 0 ? <div className="muted">No selective revisions recorded for this run.</div> : (
              <div className="stack" style={{ gap: 8 }}>
                {run.revisions.map((rev) => (
                  <div className="list-item" key={rev.revision_id}>
                    <div className="row-between">
                      <span className="table-primary">v{rev.base_version} → v{rev.target_version}</span>
                      <StatusBadge status={rev.accepted ? 'approved' : 'warning'} label={rev.status} />
                    </div>
                    <div className="secondary" style={{ fontSize: 12, marginTop: 4 }}>{rev.reason}</div>
                    <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                      Regenerated scenes: [{rev.regenerated_scenes.join(', ')}] · Reused: [{rev.reused_scene_images.join(', ')}]
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 12 }}>Human approval history</h2>
            {run.approvals.length === 0 ? <div className="muted">No approval records.</div> : (
              <div className="stack" style={{ gap: 8 }}>
                {run.approvals.map((ap) => (
                  <div className="list-item" key={ap.approval_id}>
                    <div className="row-between">
                      <span className="mono" style={{ fontSize: 11 }}>{ap.approval_id}</span>
                      <StatusBadge status={ap.status} />
                    </div>
                    <div className="secondary" style={{ fontSize: 12, marginTop: 4 }}>{ap.reason}</div>
                    {ap.decided_at && (
                      <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                        {ap.decision} by {ap.actor_id} · {formatTimestamp(ap.decided_at)}
                        {ap.explanation && <div>"{ap.explanation}"</div>}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'Artifacts' && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Run artifacts ({run.artifacts.length})</h2>
            <span className="muted" style={{ fontSize: 11 }}>Confined to output/{run.run_id}</span>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>File</th><th>Type</th><th>Size</th><th>Modified</th><th></th></tr></thead>
              <tbody>
                {run.artifacts.map((a) => (
                  <tr key={a.relative_path}>
                    <td className="mono table-primary">{a.relative_path}</td>
                    <td>{a.kind}</td>
                    <td className="mono">{formatBytes(a.size_bytes)}</td>
                    <td>{formatTimestamp(a.modified_at)}</td>
                    <td><ArtifactDownloadLink url={a.url} name={a.name} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={cancelOpen}
        title="Cancel this run?"
        message="Cancellation is cooperative: AgentOS stops after the in-flight tool call or stage finishes. Completed artifacts are preserved."
        confirmLabel="Request cancellation"
        danger
        busy={actionBusy}
        onConfirm={requestCancel}
        onCancel={() => setCancelOpen(false)}
      />
    </div>
  );
}

function TrackScore({ label, value }: { label: string; value: number | null | undefined }) {
  return (
    <div className="list-item">
      <div className="stat-value" style={{ fontSize: 20 }}>{value === null || value === undefined ? 'N/A' : value.toFixed(2)}</div>
      <div className="stat-label">{label}</div>
    </div>
  );
}

function ArtifactDownloadLink({ url, name }: { url: string; name: string }) {
  const [busy, setBusy] = useState(false);
  return (
    <button
      className="btn btn-sm btn-ghost"
      disabled={busy}
      onClick={async () => {
        setBusy(true);
        try {
          const blob = await fetchMediaBlob(url);
          const obj = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = obj;
          a.download = name;
          a.click();
          URL.revokeObjectURL(obj);
        } finally {
          setBusy(false);
        }
      }}
    >
      {busy ? '…' : 'Download'}
    </button>
  );
}
