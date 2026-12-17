import { Link, useParams } from 'react-router-dom';
import { api } from '../api/client';
import { ErrorState, ImplementationBadge, JsonViewer, LoadingState, StatusBadge } from '../components';
import { useResource } from '../hooks/useResource';
import type { AgentDetail } from '../types';
import { formatTimestamp } from '../utils/format';

export function AgentDetailPage() {
  const { agentId = '' } = useParams();
  const { data: agent, loading, error, refetch } = useResource<AgentDetail>(
    () => api.get(`/api/v1/agents/${encodeURIComponent(agentId)}`),
    [agentId],
    8000,
  );

  if (loading && !agent) return <LoadingState label="Loading agent profile…" />;
  if (error && !agent) return <ErrorState error={error} onRetry={refetch} />;
  if (!agent) return null;

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <Link to="/agents" className="muted" style={{ fontSize: 12 }}>← Agent Observatory</Link>
          <div className="row" style={{ marginTop: 4 }}>
            <h1 className="page-title">{agent.name}</h1>
            <ImplementationBadge status={agent.implementation_status} />
            <StatusBadge status={agent.operational_state} />
          </div>
          <p className="page-description">{agent.purpose}</p>
        </div>
      </div>

      {agent.notes.length > 0 && (
        <div className="stack" style={{ gap: 6 }}>
          {agent.notes.map((note) => <div key={note} className="alert alert-info">{note}</div>)}
        </div>
      )}

      <div className="grid grid-3">
        <div className="card">
          <div className="stat-value">{agent.total_executions}</div>
          <div className="stat-label">Recorded executions</div>
        </div>
        <div className="card">
          <div className="stat-value" style={agent.failed_executions > 0 ? { color: 'var(--danger)' } : undefined}>
            {agent.failed_executions}
          </div>
          <div className="stat-label">Failures / errors</div>
        </div>
        <div className="card">
          <div className="stat-value" style={{ fontSize: 16 }}>{agent.last_execution_at ? formatTimestamp(agent.last_execution_at) : 'Never'}</div>
          <div className="stat-label">Last activity</div>
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Responsibilities</h2>
          <ul className="list-clean">
            {agent.responsibilities.map((r) => <li key={r} className="list-item secondary">{r}</li>)}
          </ul>
          <h2 className="card-title" style={{ margin: '16px 0 10px' }}>Dependencies</h2>
          <div className="row">
            {agent.dependencies.map((d) => <span key={d} className="badge badge-neutral">{d}</span>)}
          </div>
        </div>
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Configuration (secrets redacted)</h2>
          <div className="kv-grid">
            <span className="kv-key">Model provider</span><span className="kv-val">{agent.model_provider || '—'}</span>
            <span className="kv-key">Model identifier</span><span className="kv-val">{agent.model_identifier || '—'}</span>
            <span className="kv-key">Registered tools</span><span className="kv-val">{agent.tool_count}</span>
          </div>
          <div style={{ marginTop: 12 }}>
            <JsonViewer value={agent.configuration} />
          </div>
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Recent executions</h2>
          {agent.recent_executions.length === 0 ? (
            <div className="muted">No recorded executions for this component yet.</div>
          ) : (
            <div className="stack" style={{ gap: 8 }}>
              {agent.recent_executions.map((ex) => (
                <Link
                  key={String(ex.run_id)}
                  to={`/runs/${encodeURIComponent(String(ex.run_id))}`}
                  className="list-item row-between"
                  style={{ display: 'flex' }}
                >
                  <span className="mono" style={{ fontSize: 11.5 }}>{String(ex.run_id)}</span>
                  <span className="muted" style={{ fontSize: 11 }}>{String(ex.events)} events</span>
                </Link>
              ))}
            </div>
          )}
        </div>
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Recent errors</h2>
          {agent.recent_errors.length === 0 ? (
            <div className="muted">No errors recorded for this component.</div>
          ) : (
            <div className="stack" style={{ gap: 8 }}>
              {agent.recent_errors.map((err) => (
                <div key={err.event_id} className="list-item">
                  <div className="row-between">
                    <span className="mono" style={{ fontSize: 11 }}>{err.event_type}</span>
                    <span className="muted" style={{ fontSize: 11 }}>{formatTimestamp(err.timestamp)}</span>
                  </div>
                  <div className="secondary" style={{ fontSize: 12, marginTop: 4 }}>
                    {String(err.data?.error || err.data?.observation_summary || 'Error')}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
