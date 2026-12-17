import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/AsyncState';
import { NewRunModal } from '../components/NewRunModal';
import { Pagination } from '../components/Pagination';
import { StatusBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import type { Page, RunStatus, RunSummary } from '../types';
import { formatDurationMs, formatTimestamp, humanize } from '../utils/format';

const RUN_STATUSES: RunStatus[] = [
  'created', 'queued', 'running', 'cancelling', 'waiting_for_approval', 'blocked', 'completed', 'failed', 'cancelled',
];

export function RunsPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState('');
  const [status, setStatus] = useState('');
  const [executionType, setExecutionType] = useState('');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [sortBy, setSortBy] = useState('created_at');
  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('desc');
  const [page, setPage] = useState(1);
  const [newRunOpen, setNewRunOpen] = useState(false);

  const query = new URLSearchParams({
    page: String(page),
    page_size: '20',
    sort_by: sortBy,
    sort_order: sortOrder,
    ...(search ? { search } : {}),
    ...(status ? { status } : {}),
    ...(executionType ? { execution_type: executionType } : {}),
    ...(dateFrom ? { date_from: dateFrom } : {}),
    ...(dateTo ? { date_to: dateTo } : {}),
  }).toString();

  const { data, loading, error, refetch } = useResource<Page<RunSummary>>(
    () => api.get(`/api/v1/runs?${query}`),
    [query],
    8000,
  );

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Run Management</h1>
          <p className="page-description">
            Persistent AgentOS workflow executions across the four-agent pipeline, legacy generators, and creative revisions.
          </p>
        </div>
        <div className="page-actions">
          <button className="btn btn-primary" onClick={() => setNewRunOpen(true)}>+ New Run</button>
        </div>
      </div>

      <div className="toolbar">
        <input
          className="input search-input"
          type="search"
          placeholder="Search by topic or run ID…"
          aria-label="Search runs"
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            setPage(1);
          }}
        />
        <select
          className="select"
          aria-label="Filter by status"
          value={status}
          onChange={(e) => {
            setStatus(e.target.value);
            setPage(1);
          }}
        >
          <option value="">All statuses</option>
          {RUN_STATUSES.map((s) => (
            <option key={s} value={s}>{humanize(s)}</option>
          ))}
        </select>
        <select
          className="select"
          aria-label="Filter by execution type"
          value={executionType}
          onChange={(e) => {
            setExecutionType(e.target.value);
            setPage(1);
          }}
        >
          <option value="">All types</option>
          <option value="pipeline">Pipeline</option>
          <option value="legacy">Legacy</option>
        </select>
        <input className="input" type="date" aria-label="From date" value={dateFrom} onChange={(e) => { setDateFrom(e.target.value); setPage(1); }} />
        <input className="input" type="date" aria-label="To date" value={dateTo} onChange={(e) => { setDateTo(e.target.value); setPage(1); }} />
        <select className="select" aria-label="Sort by" value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
          <option value="created_at">Created</option>
          <option value="duration_ms">Duration</option>
          <option value="topic">Topic</option>
          <option value="status">Status</option>
        </select>
        <button
          className="btn btn-sm"
          onClick={() => setSortOrder((o) => (o === 'desc' ? 'asc' : 'desc'))}
          aria-label={`Sort ${sortOrder === 'desc' ? 'descending' : 'ascending'}`}
        >
          {sortOrder === 'desc' ? '↓ Desc' : '↑ Asc'}
        </button>
      </div>

      {loading && !data ? (
        <LoadingState label="Loading runs…" />
      ) : error && !data ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No runs match your filters"
          message="Start a new pipeline run or adjust your search criteria."
          action={<button className="btn btn-primary" onClick={() => setNewRunOpen(true)}>Start first run</button>}
        />
      ) : (
        <>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Run / Topic</th>
                  <th>Type</th>
                  <th>Status</th>
                  <th>Created</th>
                  <th>Duration</th>
                  <th>Video</th>
                  <th>Approval</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((run) => (
                  <tr
                    key={run.run_id}
                    className="clickable"
                    onClick={() => navigate(`/runs/${encodeURIComponent(run.run_id)}`)}
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') navigate(`/runs/${encodeURIComponent(run.run_id)}`);
                    }}
                  >
                    <td style={{ maxWidth: 380 }}>
                      <div className="table-primary">{run.topic}</div>
                      <div className="mono muted" style={{ fontSize: 11 }}>{run.run_id}</div>
                    </td>
                    <td>{humanize(run.execution_type)}</td>
                    <td>
                      <StatusBadge status={run.status} pulse={run.status === 'running' || run.status === 'cancelling'} />
                      {run.current_stage && (run.status === 'running' || run.status === 'cancelling') && (
                        <div className="muted" style={{ fontSize: 11, marginTop: 3 }}>{humanize(run.current_stage)}</div>
                      )}
                    </td>
                    <td title={run.created_at}>{formatTimestamp(run.created_at)}</td>
                    <td className="mono">{formatDurationMs(run.duration_ms)}</td>
                    <td>{run.has_video ? <span className="badge badge-success">Rendered</span> : <span className="muted">—</span>}</td>
                    <td>{run.approval_status ? <StatusBadge status={run.approval_status} /> : <span className="muted">—</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination page={data.page} pageSize={data.page_size} total={data.total} onPageChange={setPage} />
        </>
      )}

      <NewRunModal open={newRunOpen} onClose={() => setNewRunOpen(false)} />
    </div>
  );
}
