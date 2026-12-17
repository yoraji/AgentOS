import { useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, LoadingState, Pagination, ScoreBadge, StatusBadge } from '../components';
import { useResource } from '../hooks/useResource';
import type { Page, VideoSummary, EvaluationSummary } from '../types';
import { formatTimestamp, humanize } from '../utils/format';

const DECISIONS = [
  'evaluation_passed', 'improvement_required', 'needs_more_evidence', 'blocked_by_quality_gate',
  'evaluation_failed', 'pending_human_approval', 'pending_evaluation',
];

export function EvaluationsPage() {
  const [params] = useSearchParams();
  const videoId = params.get('video_id') || undefined;
  const [decision, setDecision] = useState('');
  const [page, setPage] = useState(1);
  const query = new URLSearchParams({
    page: String(page),
    page_size: '20',
    ...(decision ? { decision_state: decision } : {}),
    ...(videoId ? { video_id: videoId } : {}),
  }).toString();

  const { data, loading, error, refetch } = useResource<Page<EvaluationSummary>>(
    () => api.get(`/api/v1/evaluations?${query}`),
    [query],
    10000,
  );

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Evaluation Center</h1>
          <p className="page-description">
            Evidence-driven 12-dimension post-render evaluations. Missing semantic capabilities abstain explicitly rather than fabricating scores.
          </p>
        </div>
        {videoId && (
          <div className="page-actions">
            <Link className="btn btn-ghost" to="/evaluations">Clear video filter</Link>
          </div>
        )}
      </div>

      <div className="toolbar">
        <select className="select" aria-label="Filter by decision state" value={decision} onChange={(e) => { setDecision(e.target.value); setPage(1); }}>
          <option value="">All gate decisions</option>
          {DECISIONS.map((d) => <option key={d} value={d}>{humanize(d)}</option>)}
        </select>
      </div>

      {loading && !data ? (
        <LoadingState label="Loading evaluation reports…" />
      ) : error && !data ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No evaluation reports found"
          message="Run a pipeline with auto-evaluate enabled, or open a run with a rendered video and click 'Run Evaluation'."
          action={<Link className="btn btn-primary" to="/runs">Go to Runs</Link>}
        />
      ) : (
        <>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Report / Video</th>
                  <th>Gate decision</th>
                  <th>Creative</th>
                  <th>Factual</th>
                  <th>Technical</th>
                  <th>Dimensions</th>
                  <th>Critical</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((ev) => (
                  <tr key={`${ev.report_id}-${ev.created_at}`}>
                    <td>
                      <Link to={`/evaluations/${encodeURIComponent(ev.report_id)}`} className="table-primary" style={{ color: 'var(--info)' }}>
                        {ev.video_id}
                      </Link>
                      <div className="mono muted" style={{ fontSize: 11 }}>{ev.report_id} · v{ev.version} · {ev.evaluator_model || 'unknown evaluator'}</div>
                    </td>
                    <td><StatusBadge status={ev.decision_state} /></td>
                    <td><ScoreBadge score={ev.creative_score} /></td>
                    <td><ScoreBadge score={ev.factual_score} /></td>
                    <td><ScoreBadge score={ev.technical_score} /></td>
                    <td className="mono">{ev.evaluated_dimensions}/{ev.total_dimensions}</td>
                    <td>{ev.critical_failures > 0 ? <span className="badge badge-danger">{ev.critical_failures}</span> : <span className="muted">0</span>}</td>
                    <td>{formatTimestamp(ev.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination page={data.page} pageSize={data.page_size} total={data.total} onPageChange={setPage} />
        </>
      )}
    </div>
  );
}
