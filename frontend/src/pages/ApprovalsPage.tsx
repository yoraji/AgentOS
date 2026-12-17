import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api, ApiError } from '../api/client';
import { ConfirmDialog, EmptyState, ErrorState, LoadingState, Pagination, ScoreBadge, StatusBadge, VideoPlayer } from '../components';
import { useResource } from '../hooks/useResource';
import type { ApprovalDecision, ApprovalStatus, ApprovalSummary, Page, VideoDetail } from '../types';
import { formatTimestamp, humanize } from '../utils/format';

export function ApprovalsPage() {
  const [statusFilter, setStatusFilter] = useState<ApprovalStatus | ''>('pending');
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<{ approval: ApprovalSummary; decision: ApprovalDecision } | null>(null);
  const [explanation, setExplanation] = useState('');
  const [acknowledged, setAcknowledged] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedVideo, setExpandedVideo] = useState<string | null>(null);

  const query = new URLSearchParams({
    page: String(page),
    page_size: '10',
    ...(statusFilter ? { status: statusFilter } : {}),
  }).toString();

  const { data, loading, error: loadError, refetch } = useResource<Page<ApprovalSummary>>(
    () => api.get(`/api/v1/approvals?${query}`),
    [query],
    8000,
  );

  const openDecision = (approval: ApprovalSummary, decision: ApprovalDecision) => {
    setSelected({ approval, decision });
    setExplanation('');
    setAcknowledged(false);
    setError(null);
  };

  const submitDecision = async () => {
    if (!selected || !acknowledged) return;
    setBusy(true);
    setError(null);
    try {
      await api.post(`/api/v1/approvals/${encodeURIComponent(selected.approval.approval_id)}/decision`, {
        decision: selected.decision,
        explanation,
        actor_id: 'owner',
        confirm: true,
      });
      setSelected(null);
      await refetch();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to record decision');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Human Approval Center</h1>
          <p className="page-description">
            Mandatory human review before any video can be published manually to TikTok. AgentOS never auto-publishes.
          </p>
        </div>
      </div>

      <div className="tabs" role="tablist">
        {(['pending', 'approved', 'revision_requested', 'rejected', ''] as const).map((s) => (
          <button
            key={s || 'all'}
            role="tab"
            aria-selected={statusFilter === s}
            className={`tab-btn${statusFilter === s ? ' active' : ''}`}
            onClick={() => {
              setStatusFilter(s);
              setPage(1);
            }}
          >
            {s ? humanize(s) : 'All decisions'}
          </button>
        ))}
      </div>

      {loading && !data ? (
        <LoadingState label="Loading approval queue…" />
      ) : loadError && !data ? (
        <ErrorState error={loadError} onRetry={refetch} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title={statusFilter === 'pending' ? 'Approval queue is clear' : 'No approval records found'}
          message="Rendered videos that pass pre-production checks appear here for human review."
        />
      ) : (
        <>
          <div className="stack">
            {data.items.map((ap) => (
              <div className="card" key={ap.approval_id}>
                <div className="row-between" style={{ marginBottom: 10 }}>
                  <div>
                    <div className="row">
                      <h2 className="card-title" style={{ fontSize: 15 }}>{ap.topic || ap.run_id}</h2>
                      <StatusBadge status={ap.status} />
                      <span className="badge badge-neutral">v{ap.version}</span>
                    </div>
                    <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>{ap.approval_id}</div>
                  </div>
                  <div className="row">
                    {ap.has_video && (
                      <button
                        className="btn btn-sm"
                        onClick={() => setExpandedVideo(expandedVideo === ap.approval_id ? null : ap.approval_id)}
                      >
                        {expandedVideo === ap.approval_id ? 'Hide preview' : 'Preview video'}
                      </button>
                    )}
                    <Link className="btn btn-sm btn-ghost" to={`/runs/${encodeURIComponent(ap.run_id)}`}>Run details →</Link>
                  </div>
                </div>

                <div className="grid grid-2">
                  <div>
                    {expandedVideo === ap.approval_id && ap.has_video && <ApprovalVideoPreview videoId={ap.video_id || ap.run_id} />}
                    <p className="secondary" style={{ margin: '0 0 8px' }}>{ap.reason}</p>
                    <div className="kv-grid">
                      <span className="kv-key">Proposed action</span><span className="kv-val mono" style={{ fontSize: 11.5 }}>{ap.proposed_action}</span>
                      <span className="kv-key">Requested</span><span className="kv-val">{formatTimestamp(ap.requested_at)}</span>
                      {ap.decided_at && (
                        <>
                          <span className="kv-key">Decided</span>
                          <span className="kv-val">{humanize(ap.decision)} by {ap.actor_id} · {formatTimestamp(ap.decided_at)}</span>
                          {ap.explanation && <><span className="kv-key">Explanation</span><span className="kv-val">"{ap.explanation}"</span></>}
                        </>
                      )}
                    </div>
                  </div>
                  <div>
                    <div className="row" style={{ marginBottom: 8 }}>
                      <span>Eval: {ap.decision_state ? <StatusBadge status={ap.decision_state} /> : <span className="muted">Not evaluated</span>}</span>
                    </div>
                    <div className="row" style={{ gap: 12, marginBottom: 8 }}>
                      <span>Creative <ScoreBadge score={ap.creative_score} /></span>
                      <span>Factual <ScoreBadge score={ap.factual_score} /></span>
                      <span>Technical <ScoreBadge score={ap.technical_score} /></span>
                    </div>
                    {ap.critical_failures.length > 0 && (
                      <div className="alert alert-danger" style={{ marginBottom: 8 }}>
                        {ap.critical_failures.length} critical failure(s): {ap.critical_failures.map((c: any) => c.code).join(', ')}
                      </div>
                    )}
                    {ap.warnings.map((w) => <div key={w} className="alert alert-warning" style={{ marginBottom: 6 }}>{w}</div>)}
                  </div>
                </div>

                {ap.status === 'pending' && (
                  <div className="modal-actions" style={{ borderTop: '1px solid var(--border)', paddingTop: 12 }}>
                    <button className="btn btn-danger" onClick={() => openDecision(ap, 'reject')}>Reject</button>
                    <button className="btn" onClick={() => openDecision(ap, 'request_revision')}>Request revision</button>
                    <button className="btn btn-primary" onClick={() => openDecision(ap, 'approve')}>Approve for manual publish</button>
                  </div>
                )}
              </div>
            ))}
          </div>
          <Pagination page={data.page} pageSize={data.page_size} total={data.total} onPageChange={setPage} />
        </>
      )}

      <ConfirmDialog
        open={selected !== null}
        title={selected ? `${humanize(selected.decision)} this version?` : 'Confirm decision'}
        message="This decision is persisted to the backend and approval.json. Approval permits manual TikTok publishing only — it never posts automatically."
        confirmLabel={selected ? humanize(selected.decision) : 'Confirm'}
        danger={selected?.decision === 'reject'}
        busy={busy}
        confirmDisabled={!acknowledged}
        onConfirm={submitDecision}
        onCancel={() => !busy && setSelected(null)}
      >
        <div className="stack" style={{ gap: 10 }}>
          {error && <div className="alert alert-danger">{error}</div>}
          <div className="field">
            <label className="field-label" htmlFor="approval-explanation">Explanation (optional, stored in audit trail)</label>
            <textarea
              id="approval-explanation"
              className="textarea"
              value={explanation}
              onChange={(e) => setExplanation(e.target.value)}
              placeholder="e.g. Narration and visuals verified; safe to publish manually."
            />
          </div>
          <label className="checkbox-row">
            <input type="checkbox" checked={acknowledged} onChange={(e) => setAcknowledged(e.target.checked)} />
            I confirm this consequential decision for {selected?.approval.run_id} (v{selected?.approval.version}).
          </label>
        </div>
      </ConfirmDialog>
    </div>
  );
}

function ApprovalVideoPreview({ videoId }: { videoId: string }) {
  const { data, loading, error } = useResource<VideoDetail>(() => api.get(`/api/v1/videos/${encodeURIComponent(videoId)}`), [videoId]);
  if (loading) return <LoadingState label="Loading preview…" />;
  if (error || !data) return <ErrorState error={error} />;
  return <div style={{ marginBottom: 10 }}><VideoPlayer src={data.stream_url} compact /></div>;
}
