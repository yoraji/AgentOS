import { useMemo, useState } from 'react';
import type { RunEvent } from '../../types';
import type { QuestionOutcome } from '../../types/research';
import { formatTimestamp, humanize } from '../../utils/format';
import { JsonViewer } from '../JsonViewer';
import { StatusBadge } from '../StatusBadge';

// ── Stages ───────────────────────────────────────────────────────────────
type StageState = 'not_started' | 'active' | 'done' | 'not_available' | 'failed';
interface Stage {
  key: string;
  label: string;
  state: StageState;
  note: string;
}

/** Stage states come only from events that happened. Nothing here is a timer or an estimate. */
export function deriveStages(all: RunEvent[]): Stage[] {
  const TERMINAL = ['run.completed', 'run.failed', 'run.cancelled'];
  const terminal = all.find((e) => TERMINAL.includes(e.event_type));
  // Stage states are worked out as if the run were still live, from the events before it ended; the stage that was
  // in progress when it ended is then marked failed (or not finished, on a cancel).
  const events = all.filter((e) => !TERMINAL.includes(e.event_type));
  const has = (t: string) => events.some((e) => e.event_type === t);
  const last = (pred: (e: RunEvent) => boolean) => [...events].reverse().find(pred);
  const latest = events[events.length - 1];
  const lastTool = last((e) => e.event_type === 'tool.execution_started');
  const toolRunning = latest?.event_type === 'tool.execution_started';
  const screened = events.filter((e) => e.event_type === 'discovery.searches_completed');
  const extracted = events.filter((e) => e.event_type === 'evidence.claims_extracted');
  const relations = last((e) => e.event_type === 'evidence.relations_updated');
  const check = last((e) => e.event_type === 'research.completion_check' || e.event_type === 'agent.final_accepted');
  const searching = latest?.event_type === 'discovery.searches_started' || (toolRunning && lastTool?.data?.tool_name === 'discover');
  const extracting = toolRunning && lastTool?.data?.tool_name === 'extract_evidence';
  const ended = (s: StageState): StageState => {
    if (!terminal || s !== 'active') return s;
    return terminal.event_type === 'run.failed' ? 'failed' : 'not_started';
  };
  const questions = events.find((e) => e.event_type === 'research.questions_set');
  const auditDone = last((e) => e.event_type === 'research.audit_completed');

  return [
    {
      key: 'planning', label: 'Planning',
      state: ended(questions ? 'done' : has('run.started') ? 'active' : 'not_started'),
      note: questions ? `${questions.data?.questions?.length ?? 0} questions` : '',
    },
    {
      key: 'discovery', label: 'Discovery',
      state: ended(searching ? 'active' : screened.length ? 'done' : 'not_started'),
      note: screened.length ? `${screened.length} round(s)` : '',
    },
    {
      key: 'evaluation', label: 'Source evaluation',
      state: screened.length ? 'done' : 'not_started',
      note: screened.length ? `screened by ${screened[screened.length - 1].data?.screened_by ?? '?'}` : '',
    },
    {
      key: 'acquisition', label: 'Evidence acquisition',
      state: ended(extracting ? 'active' : extracted.length ? 'done' : 'not_started'),
      note: extracted.length ? `${extracted.reduce((n, e) => n + (e.data?.papers?.length ?? 0), 0)} paper(s) read` : '',
    },
    {
      key: 'synthesis', label: 'Evidence synthesis',
      state: relations || (extracted.length && terminal) ? 'done' : 'not_started',
      note: relations ? `${relations.data?.supports ?? 0} agree · ${relations.data?.contradicts ?? 0} disagree` : extracted.length && terminal ? 'no cross-source relation found' : '',
    },
    {
      key: 'completion', label: 'Completion check',
      state: check ? 'done' : 'not_started',
      note: check ? (check.data?.accepted === false ? 'finish rejected' : check.data?.open_gaps ? 'accepted with open gaps' : 'accepted') : '',
    },
    {
      key: 'audit', label: 'Quality audit',
      state: auditDone ? (auditDone.data?.audit_status === 'failed' ? 'failed' : 'done') : 'not_started',
      note: auditDone ? humanize(auditDone.data?.audit_status) : '',
    },
  ];
}

export function StageStrip({ events }: { events: RunEvent[] }) {
  const stages = useMemo(() => deriveStages(events), [events]);
  const done = stages.filter((s) => s.state === 'done').length;
  const pct = Math.round((done / stages.length) * 100);
  return (
    <div className="stage-panel">
      <div className="stage-meter" aria-hidden="true">
        <span className="stage-meter-label">Pipeline</span>
        <div className="stage-meter-track"><div className="stage-meter-fill" style={{ width: `${pct}%` }} /></div>
        <span className="stage-meter-count mono">{done}/{stages.length} stages</span>
      </div>
      <ol className="stage-strip" aria-label="Research progress">
        {stages.map((s, i) => (
          <li key={s.key} className={`stage stage-${s.state}`} aria-current={s.state === 'active' ? 'step' : undefined}>
            <span className="stage-top">
              <span className="stage-dot" aria-hidden="true" />
              <span className="stage-index mono" aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
            </span>
            <span className="stage-label">{s.label}</span>
            <span className="stage-note">{s.state === 'not_available' ? 'Not available' : s.note || humanize(s.state)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

// ── Questions ────────────────────────────────────────────────────────────
const Q_TONE: Record<string, string> = {
  answered: 'completed',
  partially_answered: 'partial',
  contested: 'blocked',
  insufficient_evidence: 'insufficient_evidence',
  unanswered: 'not_evaluated',
  provisional: 'running',
};

export function QuestionBoard({
  events,
  final,
  onSelect,
}: {
  events: RunEvent[];
  final?: QuestionOutcome[];
  onSelect?: (q: QuestionOutcome) => void;
}) {
  const live = useMemo(() => {
    const set = events.find((e) => e.event_type === 'research.questions_set');
    const status = [...events].reverse().find((e) => e.event_type === 'research.status');
    const answered: Record<string, string[]> = status?.data?.answered_by || {};
    return ((set?.data?.questions as Array<{ number: number; text: string; perspective: string }>) || []).map((q) => ({
      ...q,
      labels: answered[String(q.number)] || [],
    }));
  }, [events]);

  if (final && final.length) {
    return (
      <ul className="question-list">
        {final.map((q) => (
          <li key={q.number}>
            <button type="button" className="question-item" data-status={q.status} onClick={() => onSelect?.(q)} disabled={!onSelect}>
              <span className="mono q-num">Q{q.number}</span>
              <span className="q-text">{q.text}<span className="muted q-meta"> · {q.perspective} · {q.claim_labels.length} claim(s), {q.independent_sources} independent source(s), {q.searches_run} search(es)</span></span>
              <StatusBadge status={Q_TONE[q.status]} label={humanize(q.status)} />
            </button>
          </li>
        ))}
      </ul>
    );
  }
  if (!live.length) return <p className="muted">Research questions appear here once the agent has planned them.</p>;
  return (
    <ul className="question-list">
      {live.map((q) => (
        <li key={q.number} className="question-item static" data-status={q.labels.length ? 'provisional' : 'unanswered'}>
          <span className="mono q-num">Q{q.number}</span>
          <span className="q-text">{q.text}<span className="muted q-meta"> · {q.perspective}</span></span>
          <StatusBadge
            status={q.labels.length ? Q_TONE.provisional : Q_TONE.unanswered}
            label={q.labels.length ? `${q.labels.length} claim(s) so far` : 'Unanswered so far'}
          />
        </li>
      ))}
      <li className="muted q-foot">Live status is provisional. The final status is set by the completion rules when the run ends.</li>
    </ul>
  );
}

// ── Timeline ─────────────────────────────────────────────────────────────
interface Entry {
  seq: number;
  time: string;
  type: string;
  title: string;
  summary: string;
  status: string;
  severity: string;
  durationMs?: number | null;
  ref?: string;
  details?: unknown;
}

function describe(e: RunEvent): Entry | null {
  const d: Record<string, any> = e.data || {};
  const base = { seq: e.seq, time: e.timestamp, type: e.event_type, status: e.status, severity: e.severity };
  switch (e.event_type) {
    case 'run.created':
      return { ...base, title: 'Investigation created', summary: d.subject || d.topic || '', details: d };
    case 'run.started':
      return { ...base, title: 'Investigation started', summary: 'ResearchAgent is running.' };
    case 'agent.started':
      return { ...base, title: 'Agent started', summary: `Budget: ${d.max_iterations} tool calls · decisions by ${humanize(d.decision_mode)}` };
    case 'research.questions_set':
      return {
        ...base,
        title: `Research plan: ${humanize(d.answer_type || 'research')} question, ${d.questions?.length ?? 0} sub-questions`,
        summary: (d.questions || []).map((q: any) => `Q${q.number} [${q.kind || q.perspective}${q.required === false ? ', optional' : ''}${q.added_by === 'planner' ? ', added by rule' : ''}] ${q.text}`).join('\n')
          + ((d.plan_notes || []).length ? `\n${d.plan_notes.join(' ')}` : ''),
        details: d,
      };
    case 'discovery.searches_started':
      return { ...base, title: `Searching ${d.searches?.length ?? 0} provider(s) · round ${d.round}`, summary: (d.searches || []).map((s: any) => `${s.source}: "${s.query}" (Q${s.question}, ${s.perspective})`).join('\n'), details: d };
    case 'discovery.searches_completed': {
      const results = d.results || [];
      return {
        ...base,
        title: `Search results · round ${d.round}`,
        summary: results.map((r: any) => `${r.source}: ${r.status}${r.status === 'ok' || r.status === 'empty' ? ` · ${r.new_items} new, ${r.duplicates} duplicate, ${r.off_topic} off-topic` : r.error ? ` · ${r.error}` : ''} (${Math.round(r.latency_ms)} ms${r.cached ? ', cached' : ''})`).join('\n')
          + `\nRelevance screened by ${d.screened_by}. Pool: ${d.pool_size} record(s).`,
        durationMs: results.length ? Math.max(...results.map((r: any) => r.latency_ms || 0)) : null,
        severity: results.some((r: any) => !['ok', 'empty'].includes(r.status)) ? 'warning' : e.severity,
        details: d,
      };
    }
    case 'evidence.claims_extracted':
      return {
        ...base,
        title: `Claims extracted from ${d.papers?.length ?? 0} paper(s)`,
        summary: (d.papers || []).flatMap((p: any) => p.claims.map((c: any) => `${c.label} → ${c.answers.length ? c.answers.map((n: number) => (n === 0 ? 'topic' : `Q${n}`)).join(', ') : 'answers nothing asked'}`)).join('\n')
          + ((d.not_extracted || []).length ? `\nNot extracted: ${d.not_extracted.join('; ')}` : ''),
        details: d,
      };
    case 'evidence.relations_updated':
      return { ...base, title: `Evidence relations: ${d.supports} confirm · ${d.contradicts} contradict`, summary: (d.relations || []).map((r: any) => `${r.relation}: ${r.a} ↔ ${r.b} — ${r.point}`).join('\n'), details: d };
    case 'research.status':
      return {
        ...base,
        title: `Research status: ${humanize(d.status)}`,
        summary: `Question coverage ${Math.round((d.question_coverage ?? 0) * 100)}% · ${d.independent_sources} independent source(s)` + ((d.gaps || []).length ? `\nGaps: ${d.gaps.join('; ')}` : ''),
        severity: d.conflicts?.length ? 'warning' : e.severity,
        details: d,
      };
    case 'research.completion_check':
      return { ...base, title: d.accepted ? 'Completion check: finish allowed' : 'Completion check: research not finished', summary: (d.gaps || []).join('\n') || humanize(d.status), severity: d.accepted ? 'info' : 'warning', details: d };
    case 'agent.final_rejected':
      return { ...base, title: `Finish rejected (${d.rejection}/2)`, summary: String(d.objection || '').slice(0, 600) };
    case 'agent.final_accepted':
      return { ...base, title: d.open_gaps ? 'Finish accepted with open gaps' : 'Finish accepted', summary: `Stop reason: ${d.stop_reason}`, severity: d.open_gaps ? 'warning' : 'info' };
    case 'agent.decision_recorded':
      if (d.status === 'final') return null;
      return { ...base, title: `Agent chose ${d.action || 'an action'}`, summary: d.decision_summary ? `Stated reason: ${d.decision_summary}` : '', details: d.arguments };
    case 'tool.execution_started':
      return null;
    case 'tool.execution_completed':
    case 'tool.execution_failed':
      return { ...base, title: `${e.event_type.endsWith('failed') ? 'Tool failed' : 'Tool finished'} · ${d.tool_name}`, summary: d.error || '', durationMs: d.latency_ms, details: d.error ? { error: d.error } : undefined };
    case 'research.synthesis_ready':
      return {
        ...base,
        title: `Synthesis written (${d.written_by === 'model' ? 'model wording, checked by rule' : 'quoted claims only'})`,
        summary: (d.direct_answer || []).map((x: any) => `${x.text} [${x.claims.join(', ')}]`).join('\n')
          + ((d.rejected || []).length ? `\n${d.rejected.length} sentence(s) removed: ${d.rejected.map((x: any) => x.reason).join('; ')}` : ''),
        details: d,
      };
    case 'research.audit_completed':
      return {
        ...base,
        title: `Research audit: ${humanize(d.audit_status)}`,
        summary: [...(d.blocking_issues || []).map((x: string) => `Blocking: ${x}`), ...(d.warnings || []).map((x: string) => `Warning: ${x}`)].join('\n'),
        severity: d.audit_status === 'failed' ? 'warning' : e.severity,
        details: d,
      };
    case 'research.final_state':
      return { ...base, title: `Final research state: ${humanize(d.research_state)}`, summary: (d.reasons || []).join('\n'), severity: d.research_state === 'complete' ? 'info' : 'warning', details: d };
    case 'run.completed':
      return { ...base, title: 'Investigation finished', summary: `Run completed · research state ${humanize(d.research_state)}` };
    case 'run.failed':
      return { ...base, title: 'Investigation failed', summary: d.error || '' };
    case 'run.cancel_requested':
      return { ...base, title: 'Cancellation requested', summary: 'Waiting for the current step to stop.' };
    case 'run.cancelled':
      return { ...base, title: 'Investigation cancelled', summary: d.reason || '' };
    case 'agent.completed':
      return { ...base, title: 'Agent stopped', summary: `${d.iterations} tool call(s) · ${humanize(d.stop_reason)}` };
    default:
      return { ...base, title: humanize(e.event_type), summary: '', details: d };
  }
}

export function ResearchTimeline({ events, emptyMessage }: { events: RunEvent[]; emptyMessage?: string }) {
  const [open, setOpen] = useState<number | null>(null);
  const entries = useMemo(() => events.map(describe).filter((x): x is Entry => x !== null), [events]);
  if (!entries.length) return <p className="muted">{emptyMessage || 'No events yet.'}</p>;
  return (
    <ol className="research-timeline" aria-live="polite">
      {entries.map((x) => (
        <li key={x.seq} className={`rt-item rt-${x.severity}`} data-kind={x.type.split('.')[0]}>
          <div className="rt-head">
            <span className="rt-time mono" title={formatTimestamp(x.time)}>{new Date(x.time).toLocaleTimeString()}</span>
            <span className="rt-title">{x.title}</span>
            {x.durationMs != null && <span className="muted mono rt-dur">{x.durationMs >= 1000 ? `${(x.durationMs / 1000).toFixed(1)} s` : `${Math.round(x.durationMs)} ms`}</span>}
            <span className="muted mono rt-type">{x.type}</span>
          </div>
          {x.summary && <div className="rt-summary">{x.summary}</div>}
          {x.details !== undefined && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setOpen(open === x.seq ? null : x.seq)} aria-expanded={open === x.seq}>
              {open === x.seq ? 'Hide data' : 'Show data'}
            </button>
          )}
          {open === x.seq && <JsonViewer value={x.details} maxHeight={260} />}
        </li>
      ))}
    </ol>
  );
}
