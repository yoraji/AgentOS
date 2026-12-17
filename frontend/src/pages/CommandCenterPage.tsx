import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/AsyncState';
import { NewRunModal } from '../components/NewRunModal';
import { ImplementationBadge, StatusBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import type { SystemOverview } from '../types';
import { formatBytes, formatDurationMs, formatRelative, formatTimestamp } from '../utils/format';

export function CommandCenterPage() {
  const [newRunOpen, setNewRunOpen] = useState(false);
  const { data, loading, error, refetch } = useResource<SystemOverview>(
    () => api.get('/api/v1/system/overview'),
    [],
    10000,
  );

  if (loading && !data) return <LoadingState label="Loading Command Center…" />;
  if (error && !data) return <ErrorState error={error} onRetry={refetch} />;
  if (!data) return null;

  const { health, agents, run_stats: stats, priorities, recent_activity: activity, capabilities } = data;

  const statCards = [
    { label: 'Total runs', value: stats.total_runs, hint: `${stats.active_runs} active` },
    { label: 'Successful runs', value: stats.successful_runs, hint: `${stats.blocked_runs} blocked by gate` },
    { label: 'Failed runs', value: stats.failed_runs, hint: 'Require investigation', tone: stats.failed_runs > 0 ? 'var(--danger)' : undefined },
    { label: 'Cancelled runs', value: stats.cancelled_runs, hint: 'Cooperatively stopped' },
    { label: 'Pending approvals', value: stats.pending_approvals, hint: 'Human decision required', tone: stats.pending_approvals > 0 ? 'var(--warning)' : undefined },
    { label: 'Avg. duration', value: formatDurationMs(stats.average_duration_ms), hint: 'Completed & gated runs' },
    { label: 'Videos produced', value: stats.videos_produced, hint: 'Across all versions' },
    { label: 'Evaluation reports', value: stats.evaluation_reports, hint: '12-dimension reports' },
  ];

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Command Center</h1>
          <p className="page-description">
            Live operational state of AgentOS — agent activity, run outcomes, pending human decisions, and system health.
          </p>
        </div>
        <div className="page-actions">
          <button className="btn btn-ghost" onClick={() => void refetch()}>
            Refresh
          </button>
          <button className="btn btn-primary" onClick={() => setNewRunOpen(true)}>
            + New Run
          </button>
        </div>
      </div>

      <section className="card" aria-label="System health">
        <div className="card-header">
          <h2 className="card-title">System health</h2>
          <span className="muted" style={{ fontSize: 11 }}>Refreshes every 10s</span>
        </div>
        <div className="row" style={{ gap: 10 }}>
          <HealthPill label="API" ok={health.api_status === 'ok'} detail={health.api_status} />
          <HealthPill label="Database" ok={health.database_status === 'ok'} detail={health.database_status} />
          <HealthPill
            label="Storage"
            ok={health.storage_status === 'ok'}
            warn={health.storage_status === 'low'}
            detail={`${formatBytes(health.storage_free_bytes)} free`}
          />
          <HealthPill label="FFmpeg" ok={health.ffmpeg_available} detail={health.ffmpeg_available ? 'Available' : 'Missing'} />
          <HealthPill label="Fonts" ok={health.fonts_available} detail={health.fonts_available ? 'Available' : 'Missing'} />
          <HealthPill label="Workers" ok detail={`${health.background_tasks_active} active`} />
          <HealthPill label="OpenAI" ok={health.provider_keys_configured.openai} detail={health.provider_keys_configured.openai ? 'Configured' : 'Offline mode'} neutral={!health.provider_keys_configured.openai} />
          <HealthPill label="TTS" ok={health.provider_keys_configured.elevenlabs || health.provider_keys_configured.openai} detail={health.provider_keys_configured.elevenlabs || health.provider_keys_configured.openai ? 'Voice configured' : 'Ambient pad only'} neutral={!health.provider_keys_configured.elevenlabs && !health.provider_keys_configured.openai} />
          <HealthPill label="VLM / ASR" ok={health.provider_keys_configured.creative_vision || health.provider_keys_configured.creative_asr} detail="Semantic backends" neutral={!health.provider_keys_configured.creative_vision && !health.provider_keys_configured.creative_asr} />
          <HealthPill label="GPU" ok={false} neutral detail="Unavailable" />
        </div>
      </section>

      <section className="grid grid-4" aria-label="Run statistics">
        {statCards.map((s) => (
          <div className="card" key={s.label}>
            <div className="stat-value" style={s.tone ? { color: s.tone } : undefined}>{s.value}</div>
            <div className="stat-label">{s.label}</div>
            <div className="stat-hint">{s.hint}</div>
          </div>
        ))}
      </section>

      <div className="grid grid-2">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Agent & subsystem status</h2>
            <Link to="/agents" className="btn btn-sm btn-ghost">Open Observatory →</Link>
          </div>
          <div className="stack" style={{ gap: 8 }}>
            {agents.map((agent) => (
              <Link
                key={agent.agent_id}
                to={`/agents/${agent.agent_id}`}
                className="list-item row-between"
                style={{ display: 'flex' }}
              >
                <div>
                  <div className="row">
                    <span className="table-primary">{agent.name}</span>
                    {agent.implementation_status !== 'operational' && <ImplementationBadge status={agent.implementation_status} />}
                  </div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                    {agent.total_executions} executions · {agent.failed_executions} errors
                    {agent.last_execution_at ? ` · ${formatRelative(agent.last_execution_at)}` : ' · never run'}
                  </div>
                </div>
                <StatusBadge status={agent.operational_state} pulse={agent.operational_state === 'running'} />
              </Link>
            ))}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Current priorities</h2>
          </div>
          <div className="stack" style={{ gap: 14 }}>
            <PriorityGroup
              title="Pending human approvals"
              total={priorities.pending_approvals.total}
              empty="No videos waiting for human approval."
              items={priorities.pending_approvals.items.map((a) => ({
                key: a.approval_id,
                to: '/approvals',
                title: a.topic || a.run_id,
                meta: `Requested ${formatRelative(a.requested_at)} · v${a.version}`,
              }))}
            />
            <PriorityGroup
              title="Failed runs needing investigation"
              total={priorities.failed_runs.total}
              empty="No failed runs recorded."
              items={priorities.failed_runs.items.map((r) => ({
                key: r.run_id,
                to: `/runs/${encodeURIComponent(r.run_id)}`,
                title: r.topic,
                meta: r.error || `Failed ${formatRelative(r.completed_at)}`,
              }))}
            />
            <PriorityGroup
              title="Critical / blocked evaluations"
              total={priorities.blocked_evaluations.total}
              empty="No evaluations blocked by critical failures."
              items={priorities.blocked_evaluations.items.map((e) => ({
                key: e.report_id,
                to: `/evaluations/${encodeURIComponent(e.report_id)}`,
                title: `${e.video_id} (v${e.version})`,
                meta: `${e.critical_failures} critical failure(s) · ${formatRelative(e.created_at)}`,
              }))}
            />
            <PriorityGroup
              title="Recent system errors"
              total={priorities.recent_errors.total}
              empty="No system errors logged."
              items={priorities.recent_errors.items.map((l) => ({
                key: String(l.log_id),
                to: l.run_id ? `/runs/${encodeURIComponent(String(l.run_id))}` : '/system',
                title: String(l.message).slice(0, 120),
                meta: `${l.logger} · ${formatTimestamp(String(l.timestamp))}`,
              }))}
            />
          </div>
        </section>
      </div>

      <div className="grid grid-2">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Recent activity</h2>
            <Link to="/runs" className="btn btn-sm btn-ghost">All runs →</Link>
          </div>
          {activity.length === 0 ? (
            <EmptyState title="No activity yet" message="Start a run to see live agent events here." />
          ) : (
            <div className="stack" style={{ gap: 6 }}>
              {activity.map((ev) => (
                <Link
                  key={ev.event_id}
                  to={`/runs/${encodeURIComponent(ev.run_id)}`}
                  className="row-between"
                  style={{ padding: '6px 0', borderBottom: '1px solid var(--border)' }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div className="row">
                      <span className="mono muted">#{ev.seq}</span>
                      <span className="table-primary" style={{ fontSize: 12.5 }}>{ev.event_type}</span>
                      {ev.agent_id && <span className="muted" style={{ fontSize: 11 }}>{ev.agent_id}</span>}
                    </div>
                    <div className="muted" style={{ fontSize: 11.5, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: 440 }}>
                      {ev.data?.decision_summary || ev.data?.observation_summary || ev.data?.stage || ev.data?.topic || ev.run_id}
                    </div>
                  </div>
                  <span className="muted" style={{ fontSize: 11, whiteSpace: 'nowrap' }} title={ev.timestamp}>
                    {formatRelative(ev.timestamp)}
                  </span>
                </Link>
              ))}
            </div>
          )}
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Verified platform capabilities</h2>
            <Link to="/system" className="btn btn-sm btn-ghost">Details →</Link>
          </div>
          <div className="stack" style={{ gap: 8 }}>
            {capabilities.map((cap) => (
              <div key={cap.capability_id} className="list-item">
                <div className="row-between">
                  <span className="table-primary" style={{ fontSize: 12.5 }}>{cap.name}</span>
                  <ImplementationBadge status={cap.status} />
                </div>
                <div className="muted" style={{ fontSize: 11.5, marginTop: 4 }}>{cap.summary}</div>
              </div>
            ))}
          </div>
        </section>
      </div>

      <NewRunModal open={newRunOpen} onClose={() => setNewRunOpen(false)} />
    </div>
  );
}

function HealthPill({
  label,
  ok,
  warn = false,
  neutral = false,
  detail,
}: {
  label: string;
  ok: boolean;
  warn?: boolean;
  neutral?: boolean;
  detail: string;
}) {
  const tone = neutral ? 'neutral' : ok ? 'success' : warn ? 'warning' : 'danger';
  return (
    <div className="list-item" style={{ padding: '6px 10px', minWidth: 118 }}>
      <div className="row" style={{ gap: 6, flexWrap: 'nowrap' }}>
        <span className={`badge-dot badge-${tone}`} style={{ background: 'currentColor' }} />
        <span style={{ fontSize: 12, fontWeight: 600 }}>{label}</span>
      </div>
      <div className="muted" style={{ fontSize: 11 }}>{detail}</div>
    </div>
  );
}

function PriorityGroup({
  title,
  total,
  empty,
  items,
}: {
  title: string;
  total: number;
  empty: string;
  items: Array<{ key: string; to: string; title: string; meta: string }>;
}) {
  return (
    <div>
      <div className="row-between" style={{ marginBottom: 6 }}>
        <span className="field-label">{title}</span>
        <span className={`badge ${total > 0 ? 'badge-warning' : 'badge-neutral'}`}>{total}</span>
      </div>
      {items.length === 0 ? (
        <div className="muted" style={{ fontSize: 12 }}>{empty}</div>
      ) : (
        <div className="stack" style={{ gap: 6 }}>
          {items.slice(0, 4).map((item) => (
            <Link key={item.key} to={item.to} className="list-item" style={{ display: 'block', padding: '8px 10px' }}>
              <div className="table-primary" style={{ fontSize: 12.5 }}>{item.title}</div>
              <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>{item.meta}</div>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
