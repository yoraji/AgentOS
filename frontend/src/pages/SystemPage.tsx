import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, ImplementationBadge, JsonViewer, LoadingState, Pagination } from '../components';
import { useResource } from '../hooks/useResource';
import type { CapabilityStatus, Page, SystemHealth } from '../types';
import { formatBytes, formatTimestamp, humanize } from '../utils/format';

const TABS = ['Health & Resources', 'Models & Providers', 'Logs & Diagnostics', 'Capabilities'] as const;

export function SystemPage() {
  const [tab, setTab] = useState<(typeof TABS)[number]>('Health & Resources');
  const [runFilter, setRunFilter] = useState('');
  const [levelFilter, setLevelFilter] = useState('');
  const [logPage, setLogPage] = useState(1);
  const [selectedLog, setSelectedLog] = useState<Record<string, any> | null>(null);

  const { data: health, loading: healthLoading, error: healthError, refetch } = useResource<SystemHealth>(
    () => api.get('/api/v1/system/health'),
    [],
    10000,
  );
  const { data: metrics } = useResource<Record<string, any>>(() => api.get('/api/v1/system/metrics'), [], 10000);
  const { data: providers } = useResource<Array<Record<string, any>>>(() => api.get('/api/v1/system/providers'), [tab]);
  const { data: capabilities } = useResource<CapabilityStatus[]>(() => api.get('/api/v1/system/capabilities'), [tab]);

  const logQuery = new URLSearchParams({
    page: String(logPage),
    page_size: '25',
    ...(runFilter ? { run_id: runFilter } : {}),
    ...(levelFilter ? { level: levelFilter } : {}),
  }).toString();
  const { data: logs, loading: logsLoading, error: logsError } = useResource<Page<Record<string, any>>>(
    () => api.get(`/api/v1/system/logs?${logQuery}`),
    [tab, logQuery],
    tab === 'Logs & Diagnostics' ? 10000 : undefined,
  );

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">System Administration</h1>
          <p className="page-description">
            Technical observability: API health, process and storage resources, redacted model providers, and correlated logs.
          </p>
        </div>
      </div>

      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} className={`tab-btn${tab === t ? ' active' : ''}`} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>

      {tab === 'Health & Resources' && (
        healthLoading && !health ? <LoadingState /> : healthError && !health ? <ErrorState error={healthError} onRetry={refetch} /> : health && (
          <div className="stack">
            <div className="grid grid-4">
              <div className="card">
                <div className="stat-value" style={{ fontSize: 20 }}>{humanize(health.api_status)}</div>
                <div className="stat-label">API status</div>
                <div className="stat-hint">Uptime: {formatDurationSafe(metrics?.api?.uptime_seconds)}</div>
              </div>
              <div className="card">
                <div className="stat-value" style={{ fontSize: 20 }}>{metrics?.api?.total_requests ?? 0}</div>
                <div className="stat-label">API requests</div>
                <div className="stat-hint">Avg latency {metrics?.api?.average_latency_ms ?? 0} ms · {metrics?.api?.auth_failures ?? 0} auth failures</div>
              </div>
              <div className="card">
                <div className="stat-value" style={{ fontSize: 20 }}>{formatBytes(health.process?.rss_bytes)}</div>
                <div className="stat-label">Process memory (RSS)</div>
                <div className="stat-hint">Load avg (1m): {health.process?.load_average_1m ?? 'unavailable'}</div>
              </div>
              <div className="card">
                <div className="stat-value" style={{ fontSize: 20 }}>{formatBytes(health.storage_free_bytes)}</div>
                <div className="stat-label">Disk free</div>
                <div className="stat-hint">of {formatBytes(health.storage_total_bytes)} total · {humanize(health.storage_status)}</div>
              </div>
            </div>
            <div className="grid grid-2">
              <div className="card">
                <h2 className="card-title" style={{ marginBottom: 10 }}>Compute & storage</h2>
                <div className="kv-grid">
                  <span className="kv-key">Database</span><span className="kv-val">{humanize(health.database_status)} (SQLite WAL)</span>
                  <span className="kv-key">FFmpeg</span><span className="kv-val">{health.ffmpeg_available ? 'Available' : 'Missing'}</span>
                  <span className="kv-key">Fonts</span><span className="kv-val">{health.fonts_available ? 'Available' : 'Missing'}</span>
                  <span className="kv-key">Active background tasks</span><span className="kv-val">{health.background_tasks_active}</span>
                  <span className="kv-key">CPU user / system</span><span className="kv-val">{health.process?.cpu_user_seconds ?? '—'}s / {health.process?.cpu_system_seconds ?? '—'}s</span>
                  <span className="kv-key">GPU usage</span><span className="kv-val"><span className="badge badge-neutral">Unavailable</span></span>
                </div>
              </div>
              <div className="card">
                <h2 className="card-title" style={{ marginBottom: 10 }}>Provider capability flags (no secrets)</h2>
                <div className="kv-grid">
                  {Object.entries(health.provider_keys_configured).map(([k, v]) => (
                    <div key={k} style={{ display: 'contents' }}>
                      <span className="kv-key">{humanize(k)}</span>
                      <span className="kv-val">{v ? <span className="badge badge-success">Configured</span> : <span className="badge badge-neutral">Not configured</span>}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )
      )}

      {tab === 'Models & Providers' && (
        <div className="grid grid-2">
          {(providers || []).map((p) => (
            <div className="card" key={p.provider_id}>
              <div className="card-header">
                <h2 className="card-title">{p.name}</h2>
                <span className={`badge ${p.configured ? 'badge-info' : 'badge-neutral'}`}>{humanize(p.availability)}</span>
              </div>
              <JsonViewer value={p} />
            </div>
          ))}
        </div>
      )}

      {tab === 'Logs & Diagnostics' && (
        <div className="stack">
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <input
              className="input search-input"
              placeholder="Filter by run ID…"
              aria-label="Filter logs by run ID"
              value={runFilter}
              onChange={(e) => { setRunFilter(e.target.value); setLogPage(1); }}
            />
            <select className="select" aria-label="Filter by level" value={levelFilter} onChange={(e) => { setLevelFilter(e.target.value); setLogPage(1); }}>
              <option value="">All levels</option>
              <option value="INFO">INFO</option>
              <option value="WARNING">WARNING</option>
              <option value="ERROR">ERROR</option>
              <option value="CRITICAL">CRITICAL</option>
            </select>
          </div>
          {logsLoading && !logs ? <LoadingState /> : logsError && !logs ? <ErrorState error={logsError} /> : !logs?.items.length ? (
            <EmptyState title="No logs match your filters" message="Application warnings and errors are persisted here with run correlation." />
          ) : (
            <>
              <div className="table-wrap">
                <table className="table">
                  <thead><tr><th>Timestamp</th><th>Level</th><th>Logger</th><th>Message</th><th>Run</th><th></th></tr></thead>
                  <tbody>
                    {logs.items.map((log) => (
                      <tr key={log.log_id}>
                        <td style={{ whiteSpace: 'nowrap' }}>{formatTimestamp(log.timestamp)}</td>
                        <td><span className={`badge ${log.level === 'ERROR' || log.level === 'CRITICAL' ? 'badge-danger' : log.level === 'WARNING' ? 'badge-warning' : 'badge-info'}`}>{log.level}</span></td>
                        <td className="mono" style={{ fontSize: 11 }}>{log.logger}</td>
                        <td style={{ maxWidth: 420 }}>{log.message}</td>
                        <td>
                          {log.run_id ? <Link className="mono" style={{ color: 'var(--info)', fontSize: 11 }} to={`/runs/${encodeURIComponent(log.run_id)}`}>{log.run_id.slice(0, 26)}…</Link> : '—'}
                        </td>
                        <td><button className="btn btn-sm btn-ghost" onClick={() => setSelectedLog(log)}>Inspect</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination page={logs.page} pageSize={logs.page_size} total={logs.total} onPageChange={setLogPage} />
            </>
          )}
        </div>
      )}

      {tab === 'Capabilities' && (
        <div className="stack">
          {(capabilities || []).map((cap) => (
            <div className="card" key={cap.capability_id}>
              <div className="row-between">
                <h2 className="card-title" style={{ fontSize: 14 }}>{cap.name}</h2>
                <ImplementationBadge status={cap.status} />
              </div>
              <p className="secondary" style={{ margin: '6px 0' }}>{cap.summary}</p>
              {cap.missing_components.length > 0 && (
                <div className="muted" style={{ fontSize: 12 }}>Missing: {cap.missing_components.join(' · ')}</div>
              )}
            </div>
          ))}
        </div>
      )}

      {selectedLog && (
        <div className="modal-overlay" onMouseDown={(e) => e.target === e.currentTarget && setSelectedLog(null)}>
          <div className="modal modal-lg" role="dialog" aria-modal="true" aria-label="Log detail">
            <h2 className="modal-title">Log entry {selectedLog.log_id}</h2>
            <JsonViewer value={selectedLog} maxHeight={500} />
            <div className="modal-actions">
              <button className="btn" onClick={() => setSelectedLog(null)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function formatDurationSafe(sec: number | undefined): string {
  if (!sec) return '—';
  const m = Math.floor(sec / 60);
  return m > 0 ? `${m}m ${Math.round(sec % 60)}s` : `${Math.round(sec)}s`;
}
