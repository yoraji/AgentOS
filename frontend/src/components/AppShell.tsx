import { useState, type ReactNode } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { api, clearToken } from '../api/client';
import { useResource } from '../hooks/useResource';
import type { Page, RunSummary, SystemHealth } from '../types';
import { formatRelative } from '../utils/format';
import { StatusBadge } from './StatusBadge';

const ICONS: Record<string, string> = {
  overview: 'M3 12l9-8 9 8M5 10v10h14V10',
  agents: 'M12 3a4 4 0 014 4v2h2v10H6V9h2V7a4 4 0 014-4z',
  runs: 'M4 6h16M4 12h16M4 18h10',
  studio: 'M4 5h16v14H4zM10 9l5 3-5 3z',
  evaluation: 'M9 11l3 3 8-8M20 12v7H4V5h12',
  auditor: 'M12 3l8 4v5c0 5-3.5 8-8 9-4.5-1-8-4-8-9V7z',
  improvement: 'M4 12a8 8 0 0114-5M20 12a8 8 0 01-14 5M18 3v4h-4M6 21v-4h4',
  approvals: 'M12 3a5 5 0 015 5v3l2 3v2H5v-2l2-3V8a5 5 0 015-5z',
  research: 'M10 4a6 6 0 104.5 10L20 20',
  memory: 'M6 3h12v18l-6-4-6 4z',
  audience: 'M4 19V9M10 19V5M16 19v-7M22 19H2',
  system: 'M12 8a4 4 0 100 8 4 4 0 000-8zM4 12H2m20 0h-2M12 4V2m0 20v-2',
  console: 'M4 5h16v11H4zM8 20h8M7 9l3 2-3 2M12 13h4',
  history: 'M12 7v5l3 2M4 12a8 8 0 108-8 8 8 0 00-7 4M4 4v4h4',
  graph: 'M6 6a2 2 0 100 .1M18 6a2 2 0 100 .1M12 18a2 2 0 100 .1M7.5 7.5l3.5 9M16.5 7.5l-3.5 9M8 6h8',
  scout: 'M12 3a9 9 0 100 18 9 9 0 000-18zM15.5 8.5l-2 5-5 2 2-5z',
};

function NavIcon({ name }: { name: string }) {
  return (
    <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={ICONS[name] || ICONS.overview} />
    </svg>
  );
}

interface NavItem {
  to: string;
  label: string;
  icon: string;
  end?: boolean;
  tag?: string;
}

const NAV_SECTIONS: Array<{ label: string; items: NavItem[] }> = [
  {
    label: 'Research Studio',
    items: [
      { to: '/research-studio', label: 'Research Console', icon: 'console', end: true },
      { to: '/investigations', label: 'Investigations', icon: 'history' },
      { to: '/research-studio/evidence', label: 'Evidence Explorer', icon: 'research' },
      { to: '/research-studio/graph', label: 'Research Graph', icon: 'graph' },
      { to: '/research-studio/evaluation', label: 'Research Evaluation', icon: 'evaluation' },
      { to: '/research-studio/settings', label: 'Settings', icon: 'system' },
    ],
  },
  {
    label: 'Operations',
    items: [
      { to: '/', label: 'Command Center', icon: 'overview', end: true },
      { to: '/scout', label: 'Content Scout', icon: 'scout' },
      { to: '/agents', label: 'Agents', icon: 'agents' },
      { to: '/runs', label: 'Runs', icon: 'runs' },
      { to: '/approvals', label: 'Approvals', icon: 'approvals' },
    ],
  },
  {
    label: 'Creative Intelligence',
    items: [
      { to: '/studio', label: 'Creative Studio', icon: 'studio' },
      { to: '/evaluations', label: 'Evaluation Center', icon: 'evaluation' },
      { to: '/improvements', label: 'Improvement Center', icon: 'improvement', tag: 'Partial' },
      { to: '/auditor', label: 'Auditor', icon: 'auditor', tag: 'Planned' },
    ],
  },
  {
    label: 'Knowledge & Growth',
    items: [
      { to: '/research', label: 'Research & Evidence', icon: 'research' },
      { to: '/memory', label: 'Creative Memory', icon: 'memory', tag: 'Planned' },
      { to: '/audience', label: 'Audience Intelligence', icon: 'audience', tag: 'Partial' },
      { to: '/system', label: 'System Administration', icon: 'system' },
    ],
  },
];

const ROUTE_TITLES: Array<[RegExp, string]> = [
  [/^\/research-studio\/evidence/, 'Research Studio · Evidence Explorer'],
  [/^\/research-studio\/graph/, 'Research Studio · Research Graph'],
  [/^\/research-studio\/evaluation/, 'Research Studio · Research Evaluation'],
  [/^\/research-studio\/settings/, 'Research Studio · Settings'],
  [/^\/research-studio/, 'Research Studio · Research Console'],
  [/^\/investigations\/compare/, 'Research Studio · Compare'],
  [/^\/investigations\/.+/, 'Research Studio · Investigation'],
  [/^\/investigations/, 'Research Studio · Investigations'],
  [/^\/$/, 'Command Center'],
  [/^\/agents\/.+/, 'Agent Inspector'],
  [/^\/agents/, 'Agent Observatory'],
  [/^\/runs\/.+/, 'Run Execution Inspector'],
  [/^\/runs/, 'Run Management'],
  [/^\/studio\/.+/, 'Video Workspace'],
  [/^\/studio/, 'Creative Studio'],
  [/^\/evaluations\/.+/, 'Evaluation Report'],
  [/^\/evaluations/, 'Evaluation Center'],
  [/^\/improvements/, 'Improvement & Revision Center'],
  [/^\/auditor/, 'Independent AI Auditor'],
  [/^\/approvals/, 'Human Approval Center'],
  [/^\/research\/.+/, 'Research Traceability'],
  [/^\/research/, 'Research & Evidence Explorer'],
  [/^\/memory/, 'Creative Memory'],
  [/^\/audience/, 'Audience Intelligence'],
  [/^\/system/, 'System Administration'],
];

export function AppShell({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const { data: health } = useResource<SystemHealth>(() => api.get('/api/v1/system/health'), [], 15000);
  const { data: pending } = useResource<Page<RunSummary>>(
    () => api.get('/api/v1/runs?status=waiting_for_approval&page_size=1'),
    [],
    15000,
  );
  const title = ROUTE_TITLES.find(([re]) => re.test(location.pathname))?.[1] || 'AgentOS Control Center';

  return (
    <div className="app-shell">
      <aside className={`sidebar${mobileOpen ? ' open' : ''}`} aria-label="Primary navigation">
        <div className="brand">
          <div className="brand-mark">AO</div>
          <div>
            <div className="brand-title">AgentOS</div>
            <div className="brand-subtitle">Control Center</div>
          </div>
        </div>
        <nav onClick={() => setMobileOpen(false)}>
          {NAV_SECTIONS.map((section) => (
            <div key={section.label}>
              <div className="nav-section-label">{section.label}</div>
              {section.items.map((item) => (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
                >
                  <span className="nav-link-left">
                    <NavIcon name={item.icon} />
                    {item.label}
                  </span>
                  {item.to === '/approvals' && pending && pending.total > 0 ? (
                    <span className="badge badge-warning">{pending.total}</span>
                  ) : item.tag ? (
                    <span className="badge badge-neutral" style={{ fontSize: 10, padding: '0 6px' }}>
                      {item.tag}
                    </span>
                  ) : null}
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div>Editorial identity</div>
          <div style={{ color: 'var(--text-secondary)', marginTop: 2 }}>
            "Understand yourself. Discover the future. Become more."
          </div>
        </div>
      </aside>

      <header className="topbar">
        <div className="row">
          <button
            className="btn btn-ghost btn-sm mobile-menu-btn"
            onClick={() => setMobileOpen((v) => !v)}
            aria-label="Toggle navigation menu"
          >
            Menu
          </button>
          <span className="topbar-title">{title}</span>
        </div>
        <div className="topbar-right">
          {health ? (
            <>
              <span title={`Database: ${health.database_status} · FFmpeg: ${health.ffmpeg_available ? 'available' : 'missing'}`}>
                <StatusBadge
                  status={health.database_status === 'ok' && health.ffmpeg_available ? 'operational' : 'failed'}
                  label={health.database_status === 'ok' ? 'Systems nominal' : 'Degraded'}
                />
              </span>
              {health.background_tasks_active > 0 && (
                <span className="badge badge-info">{health.background_tasks_active} active task(s)</span>
              )}
              <span className="muted" title="Errors recorded since local database initialization">
                {health.recent_error_count} errors
              </span>
            </>
          ) : (
            <StatusBadge status="connecting" label="Connecting…" />
          )}
          <button className="btn btn-sm btn-ghost" onClick={clearToken} title="Clear session token">
            Lock
          </button>
        </div>
      </header>

      <main className="main-content">
        <div className="page-container">{children}</div>
      </main>
    </div>
  );
}
