import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api, ApiError } from '../api/client';
import { ConfirmDialog, EmptyState, ErrorState, ImplementationBadge, JsonViewer, LoadingState, StatusBadge } from '../components';
import { useResource } from '../hooks/useResource';
import type { CapabilityStatus, RevisionSummary } from '../types';
import { formatTimestamp } from '../utils/format';

export function ImprovementsPage() {
  const { data: revisions, loading, error, refetch } = useResource<RevisionSummary[]>(() => api.get('/api/v1/revisions'), [], 10000);
  const { data: capabilities } = useResource<CapabilityStatus[]>(() => api.get('/api/v1/system/capabilities'), []);
  const [runId, setRunId] = useState('');
  const [maxAttempts, setMaxAttempts] = useState(1);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);

  const cap = capabilities?.find((c) => c.capability_id === 'revision_controller');

  const startRevision = async () => {
    if (!runId.trim()) return;
    setBusy(true);
    setActionError(null);
    try {
      await api.post(`/api/v1/runs/${encodeURIComponent(runId.trim())}/revisions?max_attempts=${maxAttempts}`);
      setConfirmOpen(false);
      setTimeout(() => void refetch(), 1500);
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : 'Failed to start revision');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="row">
            <h1 className="page-title">Improvement & Revision Center</h1>
            <ImplementationBadge status="partial" />
          </div>
          <p className="page-description">
            Selective, content-addressed revisions into immutable versions/v&lt;n&gt;/ directories, with factual and technical regression vetoes.
          </p>
        </div>
      </div>

      <div className="alert alert-warning">
        <div>
          <strong>Partial implementation (verified on disk):</strong> RevisionController, AssetGraph, and VersionEvaluator are operational.
          Missing: {cap?.missing_components.join('; ') || 'unified closed-loop engine and automatic VerificationCriterion evaluation'}.
          Every revised version still requires human approval.
        </div>
      </div>

      <section className="card">
        <h2 className="card-title" style={{ marginBottom: 10 }}>Request a selective revision</h2>
        <div className="toolbar" style={{ marginBottom: 0 }}>
          <input
            className="input search-input"
            placeholder="Run ID with a rendered final.mp4…"
            aria-label="Run ID to revise"
            value={runId}
            onChange={(e) => setRunId(e.target.value)}
          />
          <select className="select" aria-label="Maximum revision attempts" value={maxAttempts} onChange={(e) => setMaxAttempts(Number(e.target.value))}>
            <option value={1}>1 attempt</option>
            <option value={2}>2 attempts</option>
            <option value={3}>3 attempts</option>
          </select>
          <button className="btn btn-primary" disabled={!runId.trim()} onClick={() => { setActionError(null); setConfirmOpen(true); }}>
            Plan & run revision
          </button>
        </div>
        {actionError && <div className="alert alert-danger" style={{ marginTop: 10 }}>{actionError}</div>}
      </section>

      {loading && !revisions ? (
        <LoadingState label="Loading revision history…" />
      ) : error && !revisions ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : !revisions || revisions.length === 0 ? (
        <EmptyState
          title="No selective revisions recorded yet"
          message="Revisions appear here after RevisionController renders a candidate version into output/<run_id>/versions/v<n>/."
        />
      ) : (
        <div className="stack">
          {revisions.map((rev) => (
            <div className="card" key={rev.revision_id}>
              <div className="row-between">
                <div>
                  <div className="row">
                    <h2 className="card-title" style={{ fontSize: 14 }}>v{rev.base_version} → v{rev.target_version}</h2>
                    <StatusBadge status={rev.accepted ? 'approved' : 'warning'} label={rev.status} />
                    {rev.requires_human_review && <StatusBadge status="human_review_required" />}
                  </div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                    <Link to={`/runs/${encodeURIComponent(rev.run_id)}`} className="mono" style={{ color: 'var(--info)' }}>{rev.run_id}</Link>
                    {' · '}{formatTimestamp(rev.created_at)}
                  </div>
                </div>
                <div className="row">
                  <Link className="btn btn-sm" to={`/studio/${encodeURIComponent(`${rev.run_id}__v${rev.target_version}`)}`}>View v{rev.target_version} →</Link>
                  <button className="btn btn-sm btn-ghost" onClick={() => setExpanded(expanded === rev.revision_id ? null : rev.revision_id)}>
                    {expanded === rev.revision_id ? 'Hide details' : 'Inspect plan & comparison'}
                  </button>
                </div>
              </div>
              <p className="secondary" style={{ margin: '8px 0' }}>{rev.reason}</p>
              <div className="row" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                <span>Regenerated scenes: [{rev.regenerated_scenes.join(', ') || 'none'}]</span>
                <span>· Reused images: [{rev.reused_scene_images.join(', ') || 'none'}]</span>
                <span>· Reused audio: [{rev.reused_audio_scenes.join(', ') || 'none'}]</span>
              </div>
              {rev.errors.length > 0 && (
                <div className="alert alert-danger" style={{ marginTop: 8 }}>{rev.errors.join(' · ')}</div>
              )}
              {expanded === rev.revision_id && (
                <div className="grid grid-2" style={{ marginTop: 12 }}>
                  <div><div className="field-label" style={{ marginBottom: 4 }}>Revision plan</div><JsonViewer value={rev.plan} /></div>
                  <div><div className="field-label" style={{ marginBottom: 4 }}>Version comparison</div><JsonViewer value={rev.comparison} /></div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      <ConfirmDialog
        open={confirmOpen}
        title="Run selective creative revision?"
        message="RevisionController will create a new immutable version under versions/v<n>/ without overwriting prior versions. Image/TTS regeneration may call external providers if configured; revision budgets and StopController limits apply."
        confirmLabel="Start revision"
        busy={busy}
        onConfirm={startRevision}
        onCancel={() => !busy && setConfirmOpen(false)}
      />
    </div>
  );
}
