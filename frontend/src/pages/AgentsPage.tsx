import { Fragment, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, ImplementationBadge, JsonViewer, LoadingState, StatusBadge } from '../components';
import { useResource } from '../hooks/useResource';
import type { AgentSummary, ToolSummary } from '../types';
import { formatRelative } from '../utils/format';

export function AgentsPage() {
  const [showTools, setShowTools] = useState(false);
  const [expandedTool, setExpandedTool] = useState<string | null>(null);
  const { data: agents, loading, error, refetch } = useResource<AgentSummary[]>(() => api.get('/api/v1/agents'), [], 8000);
  const { data: tools } = useResource<ToolSummary[]>(() => api.get('/api/v1/tools'), [showTools]);

  if (loading && !agents) return <LoadingState label="Loading Agent Observatory…" />;
  if (error && !agents) return <ErrorState error={error} onRetry={refetch} />;
  if (!agents) return null;

  const coreIds = ['research_agent', 'script_agent', 'quality_agent', 'production_agent'];
  const core = agents.filter((a) => coreIds.includes(a.agent_id));
  const supporting = agents.filter((a) => !coreIds.includes(a.agent_id));

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Agent Observatory</h1>
          <p className="page-description">
            Inspect the four core AgentOS agents, supporting intelligence subsystems, registered tools, and real execution statistics.
          </p>
        </div>
        <div className="page-actions">
          <button className="btn" onClick={() => setShowTools((v) => !v)}>
            {showTools ? 'Hide Tool Registry' : 'Tool Registry Explorer'}
          </button>
        </div>
      </div>

      <section>
        <div className="nav-section-label" style={{ paddingLeft: 0 }}>Core four-agent pipeline</div>
        <div className="grid grid-2">
          {core.map((agent) => <AgentCard key={agent.agent_id} agent={agent} />)}
        </div>
      </section>

      <section>
        <div className="nav-section-label" style={{ paddingLeft: 0 }}>Supporting intelligence & creative subsystems</div>
        <div className="grid grid-2">
          {supporting.map((agent) => <AgentCard key={agent.agent_id} agent={agent} />)}
        </div>
      </section>

      {showTools && (
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Tool Registry Explorer ({tools?.length ?? 0} registered tools)</h2>
            <span className="muted" style={{ fontSize: 11 }}>Read-only · arbitrary tool execution is disabled</span>
          </div>
          {!tools?.length ? (
            <EmptyState title="No tools registered" />
          ) : (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Tool</th>
                    <th>Owner</th>
                    <th>Timeout</th>
                    <th>Permissions</th>
                    <th>Calls (ok / fail)</th>
                    <th>Last executed</th>
                    <th>Schema</th>
                  </tr>
                </thead>
                <tbody>
                  {tools.map((tool) => (
                    <Fragment key={tool.name}>
                      <tr>
                        <td>
                          <div className="table-primary mono">{tool.name}</div>
                          <div className="muted" style={{ fontSize: 11, maxWidth: 340 }}>{tool.description}</div>
                        </td>
                        <td>{tool.owner_agent}</td>
                        <td className="mono">{tool.timeout_seconds}s</td>
                        <td>{tool.permissions.join(', ')}</td>
                        <td className="mono">{tool.total_calls} ({tool.successful_calls} / {tool.failed_calls})</td>
                        <td>{tool.last_executed_at ? formatRelative(tool.last_executed_at) : 'Never'}</td>
                        <td>
                          <button
                            className="btn btn-sm btn-ghost"
                            onClick={() => setExpandedTool(expandedTool === tool.name ? null : tool.name)}
                          >
                            {expandedTool === tool.name ? 'Hide' : 'Inspect'}
                          </button>
                        </td>
                      </tr>
                      {expandedTool === tool.name && (
                        <tr>
                          <td colSpan={7} style={{ background: 'var(--bg-elevated)' }}>
                            <JsonViewer value={tool.parameters} />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

function AgentCard({ agent }: { agent: AgentSummary }) {
  const unavailable = agent.implementation_status === 'unavailable';
  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="row">
            <h3 className="card-title" style={{ fontSize: 15 }}>{agent.name}</h3>
            <ImplementationBadge status={agent.implementation_status} />
          </div>
          <div className="muted" style={{ fontSize: 11.5, marginTop: 2 }}>
            {agent.model_provider ? `${agent.model_provider} · ${agent.model_identifier}` : 'No model runtime'}
          </div>
        </div>
        <StatusBadge status={agent.operational_state} pulse={agent.operational_state === 'running'} />
      </div>
      <p className="secondary" style={{ margin: '0 0 10px', fontSize: 12.5 }}>{agent.purpose}</p>
      <div className="row" style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 10 }}>
        <span>{agent.tool_count} tools</span>
        <span>· {agent.total_executions} executions</span>
        <span>· {agent.failed_executions} errors</span>
      </div>
      <Link className={`btn btn-sm${unavailable ? ' btn-ghost' : ''}`} to={`/agents/${agent.agent_id}`}>
        Inspect profile →
      </Link>
    </div>
  );
}
