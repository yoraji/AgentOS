import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, LoadingState, Pagination, ScoreBadge } from '../components';
import { useResource } from '../hooks/useResource';
import type { Page, ResearchSummary } from '../types';
import { formatTimestamp, humanize } from '../utils/format';

export function ResearchPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const query = new URLSearchParams({ page: String(page), page_size: '20', ...(search ? { search } : {}) }).toString();
  const { data, loading, error, refetch } = useResource<Page<ResearchSummary>>(
    () => api.get(`/api/v1/research?${query}`),
    [query],
  );

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Research & Evidence Explorer</h1>
          <p className="page-description">
            Trace every topic from ResearchBrief → sources → verbatim claims → EvidenceGraph → verified script beats.
          </p>
        </div>
      </div>

      <div className="toolbar">
        <input
          className="input search-input"
          type="search"
          placeholder="Search research topics or run IDs…"
          aria-label="Search research"
          value={search}
          onChange={(e) => { setSearch(e.target.value); setPage(1); }}
        />
      </div>

      {loading && !data ? (
        <LoadingState label="Loading research briefs…" />
      ) : error && !data ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState title="No research briefs found" message="Research briefs are stored for runs executed through ResearchAgent." />
      ) : (
        <>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Topic / Title</th>
                  <th>Pillar</th>
                  <th>Sources</th>
                  <th>Claims</th>
                  <th>Unsupported</th>
                  <th>Confidence</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((r) => (
                  <tr key={r.run_id} className="clickable" onClick={() => navigate(`/research/${encodeURIComponent(r.run_id)}`)}>
                    <td>
                      <Link to={`/research/${encodeURIComponent(r.run_id)}`} className="table-primary" style={{ color: 'var(--info)' }}>{r.topic}</Link>
                      <div className="muted" style={{ fontSize: 11 }}>{r.title}</div>
                    </td>
                    <td>{humanize(r.content_pillar)}</td>
                    <td className="mono">{r.source_count}</td>
                    <td className="mono">{r.claim_count}</td>
                    <td>{r.unsupported_statements === null || r.unsupported_statements === undefined ? '—' : r.unsupported_statements > 0 ? <span className="badge badge-danger">{r.unsupported_statements}</span> : <span className="badge badge-success">0</span>}</td>
                    <td><ScoreBadge score={r.confidence !== null ? r.confidence * 10 : null} /></td>
                    <td>{formatTimestamp(r.created_at)}</td>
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
