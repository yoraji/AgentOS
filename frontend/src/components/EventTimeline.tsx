import { useState } from 'react';
import type { RunEvent } from '../types';
import { formatSeconds, formatTimestamp, humanize } from '../utils/format';
import { JsonViewer } from './JsonViewer';
import { StatusBadge } from './StatusBadge';

interface TimelineEntry {
  key: string;
  seq: number;
  timestamp: string;
  kind: 'decision' | 'tool' | 'stage' | 'lifecycle';
  title: string;
  summary: string;
  status: string;
  severity: string;
  agent?: string | null;
  latencyMs?: number | null;
  details?: Record<string, unknown>;
  provenance?: string;
}

function buildEntries(events: RunEvent[]): TimelineEntry[] {
  const entries: TimelineEntry[] = [];
  const toolStarts = new Map<string, RunEvent>();

  for (const ev of events) {
    const d = ev.data || {};
    const base = {
      key: ev.event_id,
      seq: ev.seq,
      timestamp: ev.timestamp,
      status: ev.status,
      severity: ev.severity,
      agent: ev.agent_id,
      provenance: ev.provenance,
    };

    if (ev.event_type === 'tool.execution_started') {
      toolStarts.set(`${ev.run_id}:${d.tool_name}:${d.iteration}`, ev);
      continue;
    }

    if (ev.event_type === 'agent.decision_recorded') {
      entries.push({
        ...base,
        kind: 'decision',
        title: d.status === 'final' ? 'Final decision' : `Decision · Step ${d.step ?? d.iteration ?? ''}`,
        summary: d.decision_summary || d.observation_summary || 'Decision recorded',
        details: d.action ? { selected_action: d.action, arguments: d.arguments } : undefined,
      });
    } else if (ev.event_type === 'tool.execution_completed' || ev.event_type === 'tool.execution_failed') {
      const failed = ev.event_type === 'tool.execution_failed';
      const matchedStart = toolStarts.get(`${ev.run_id}:${d.tool_name}:${d.iteration}`);
      entries.push({
        ...base,
        kind: 'tool',
        title: `${failed ? 'Tool failed' : 'Tool executed'} · ${d.tool_name || d.action || 'unknown'}`,
        summary: d.observation_summary || d.error || (failed ? 'Tool execution failed' : 'Tool completed'),
        status: failed ? 'failed' : 'completed',
        severity: failed ? 'error' : ev.severity,
        latencyMs: d.latency_ms ?? null,
        details: {
          arguments: d.arguments ?? matchedStart?.data?.arguments ?? {},
          ...(d.error ? { error: d.error } : {}),
          ...(d.observation_summary ? { observation: d.observation_summary } : {}),
        },
      });
    } else if (ev.event_type === 'run.stage_started' || ev.event_type === 'run.stage_completed') {
      const { agent_name: _ignored, stage, ...rest } = d;
      entries.push({
        ...base,
        kind: 'stage',
        title: `${ev.event_type === 'run.stage_started' ? 'Stage started' : 'Stage completed'} · ${humanize(stage)}`,
        summary: stage === 'quality_gate' && 'approved' in rest
          ? `Approved: ${String(rest.approved)} · fact=${rest.fact_check_score ?? '—'} · originality=${rest.originality_score ?? '—'}`
          : Object.keys(rest).length
            ? JSON.stringify(rest).slice(0, 180)
            : `Agent: ${ev.agent_id || '—'}`,
        status: ev.status,
        details: Object.keys(rest).length ? rest : undefined,
      });
    } else if (ev.event_type.startsWith('run.') || ev.event_type.startsWith('approval.') || ev.event_type.startsWith('evaluation.') || ev.event_type.startsWith('revision.')) {
      const { tool_name: _t, ...rest } = d;
      entries.push({
        ...base,
        kind: 'lifecycle',
        title: humanize(ev.event_type),
        summary: rest.error || rest.reason || rest.topic || rest.final_status || rest.decision_state || '',
        details: Object.keys(rest).length ? rest : undefined,
      });
    }
  }
  return entries;
}

export function EventTimeline({ events, emptyMessage }: { events: RunEvent[]; emptyMessage?: string }) {
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const entries = buildEntries(events);

  if (!entries.length) {
    return <div className="muted" style={{ padding: 12 }}>{emptyMessage || 'No execution events recorded yet.'}</div>;
  }

  const toggle = (key: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  return (
    <div className="timeline">
      {entries.map((entry) => {
        const isOpen = expanded.has(entry.key);
        const markerClass =
          entry.severity === 'error'
            ? 'error'
            : entry.status === 'final'
              ? 'final'
              : entry.kind === 'tool' || entry.status === 'completed'
                ? 'success'
                : '';
        return (
          <div className="timeline-item" key={entry.key}>
            <div
              className="timeline-item-header"
              role="button"
              tabIndex={0}
              aria-expanded={isOpen}
              onClick={() => entry.details && toggle(entry.key)}
              onKeyDown={(e) => {
                if (entry.details && (e.key === 'Enter' || e.key === ' ')) {
                  e.preventDefault();
                  toggle(entry.key);
                }
              }}
            >
              <span className={`timeline-marker ${markerClass}`} />
              <div className="timeline-body">
                <div className="row-between">
                  <span className="timeline-summary">{entry.summary}</span>
                  {entry.details && <span className="muted" style={{ fontSize: 11 }}>{isOpen ? '▾' : '▸'}</span>}
                </div>
                <div className="timeline-meta">
                  <span>{entry.title}</span>
                  {entry.agent && <span>· {entry.agent}</span>}
                  {entry.latencyMs !== null && entry.latencyMs !== undefined && <span>· {formatSeconds(entry.latencyMs / 1000)}</span>}
                  <span title={entry.timestamp}>· {formatTimestamp(entry.timestamp)}</span>
                  {entry.severity === 'error' && <StatusBadge status="failed" label="Error" />}
                  {entry.provenance === 'historical_artifact' && <span>· indexed from artifact</span>}
                </div>
              </div>
            </div>
            {isOpen && entry.details && (
              <div className="timeline-details">
                <JsonViewer value={entry.details} />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
