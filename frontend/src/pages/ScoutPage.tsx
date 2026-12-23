import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { api, ApiError } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/AsyncState';
import { NewRunModal } from '../components/NewRunModal';
import { evidenceLabel, ScoutPickCard, signalLabel } from '../components/ScoutPickCard';
import { StatusBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import { useRunEvents } from '../hooks/useRunEvents';
import type { Page, RunEvent, ScoutPick, ScoutRunDetail, ScoutRunSummary } from '../types';
import { formatDurationMs, formatRelative, formatTimestamp } from '../utils/format';

const ACTIVE = new Set(['created', 'queued', 'running', 'cancelling']);
const enc = encodeURIComponent;

const STAGES: Record<string, string> = {
  gathering: 'Gathering candidates',
  searching: 'Searching research',
  checking_evidence: 'Checking evidence',
  checking_repeats: 'Checking past reels',
  checking_performance: 'Reading channel performance',
  proposing: 'Proposing angles',
  finishing: 'Choosing the best picks',
};

/** Strips the executor's "Tool 'x' failed: ValueError: " prefix so a refusal reads as the reason itself. */
function plainError(error: unknown): string {
  return String(error ?? '').replace(/^Tool '[^']+' failed: (?:ValueError: )?/, '');
}

function firstLine(text: unknown, max = 180): string {
  const line = String(text ?? '').split('\n').find((l) => l.trim()) ?? '';
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

function toolStarted(tool: string, args: Record<string, any>): string {
  switch (tool) {
    case 'gather_candidates':
      return 'Gathering ranked candidates: Wikipedia reading, recent research, evidence depth';
    case 'search_fresh_research':
      return `Searching ${args.source === 'arxiv' ? 'arXiv preprints' : 'OpenAlex'} for “${args.query}”`;
    case 'check_evidence_depth':
      return `Checking evidence for “${args.research_query}”`;
    case 'check_past_runs':
      return `Checking past reels for “${args.topic}”`;
    case 'check_performance':
      return 'Reading what worked on the channel';
    case 'propose_angle':
      return `Proposing “${args.angle}” (keywords: ${args.research_query})`;
    default:
      return `Running ${tool}`;
  }
}

export interface ActivityLine {
  key: string;
  time: string;
  tone: 'info' | 'success' | 'warning' | 'danger' | 'muted';
  text: string;
}

/** Turns the run's events into plain sentences. Accepted angles are shown as cards, not here. */
export function scoutActivity(events: RunEvent[]): ActivityLine[] {
  const lines: ActivityLine[] = [];
  for (const e of events) {
    const d = e.data || {};
    const add = (tone: ActivityLine['tone'], text: string) => lines.push({ key: `${e.seq}`, time: e.timestamp, tone, text });
    switch (e.event_type) {
      case 'run.started':
        add('info', 'Scout started');
        break;
      case 'agent.decision_recorded':
        if (d.decision_summary && d.status !== 'error') add('muted', `Agent: ${firstLine(d.decision_summary, 220)}`);
        break;
      case 'tool.execution_started':
        add('info', toolStarted(String(d.tool_name), d.arguments || {}));
        break;
      case 'tool.execution_completed':
        add('success', firstLine(d.observation_summary));
        break;
      case 'tool.execution_failed':
        add(d.tool_name === 'propose_angle' ? 'warning' : 'danger',
          `${d.tool_name === 'propose_angle' ? 'Refused' : 'Failed'}: ${firstLine(plainError(d.error), 260)}`);
        break;
      case 'agent.final_rejected':
        add('warning', `Not finished yet: ${firstLine(d.objection, 220)}`);
        break;
      case 'agent.provider_failed':
        add('danger', `Model provider failed (${d.category ?? 'error'}): ${firstLine(d.message, 200)}`);
        break;
      case 'run.cancel_requested':
        add('warning', 'Cancellation requested');
        break;
      case 'run.completed':
        add('success', `Finished with ${d.pick_count ?? 0} pick(s)`);
        break;
      case 'run.failed':
        add('danger', `Failed: ${firstLine(d.error, 260)}`);
        break;
      case 'run.cancelled':
        add('warning', 'Cancelled');
        break;
      default:
        break;
    }
  }
  return lines;
}

function Elapsed({ since }: { since: string }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const seconds = Math.max(0, Math.round((now - new Date(since).getTime()) / 1000));
  return <span className="mono">{Math.floor(seconds / 60)}m {String(seconds % 60).padStart(2, '0')}s</span>;
}

function ScoutRunView({ runId, onMake, onChanged }: { runId: string; onMake: (pick: ScoutPick) => void; onChanged: () => void }) {
  const { data, loading, error, refetch } = useResource<ScoutRunDetail>(() => api.get(`/api/v1/scouts/${enc(runId)}`), [runId], 3000);
  const { events, finished } = useRunEvents(runId);
  const [cancelError, setCancelError] = useState<string | null>(null);

  useEffect(() => {
    if (finished) {
      void refetch();
      onChanged();
    }
  }, [finished, refetch, onChanged]);

  const activity = useMemo(() => scoutActivity(events), [events]);
  const livePicks = useMemo(
    () => events.filter((e) => e.event_type === 'scout.angle_accepted').map((e) => e.data as unknown as ScoutPick),
    [events],
  );

  if (loading && !data) return <LoadingState />;
  if (error && !data) return <ErrorState error={error} onRetry={refetch} />;
  if (!data) return null;

  const active = ACTIVE.has(data.status);
  const result = data.result;
  const picks = result?.picks ?? livePicks;

  const cancel = async () => {
    setCancelError(null);
    try {
      await api.post(`/api/v1/scouts/${enc(runId)}/cancel`);
      await refetch();
    } catch (err) {
      setCancelError(err instanceof ApiError ? err.message : 'Could not cancel');
    }
  };

  return (
    <div className="stack" style={{ gap: 16 }}>
      <div className="card stack" style={{ gap: 8 }}>
        <div className="row-between">
          <div className="row" style={{ gap: 10, alignItems: 'center' }}>
            <StatusBadge status={data.status} pulse={active} />
            {active && <span className="secondary">{STAGES[data.current_stage ?? ''] ?? 'Starting'}…</span>}
            {active && <Elapsed since={data.created_at} />}
          </div>
          {active && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={cancel} disabled={data.cancel_requested}>
              {data.cancel_requested ? 'Cancelling…' : 'Cancel'}
            </button>
          )}
        </div>
        <div className="small muted">
          Started {formatTimestamp(data.created_at)}
          {data.duration_ms !== null && !active && ` · took ${formatDurationMs(data.duration_ms)}`}
          {result && ` · ${result.candidates_seen} candidates considered · ${result.iterations} tool calls`}
          {result?.decision_mode === 'offline_policy' && ' · no model (offline policy)'}
        </div>
        {cancelError && <div className="alert alert-danger">{cancelError}</div>}
        {data.error && <div className="alert alert-danger">{data.error}</div>}
        {result?.notes.map((note) => (
          <div key={note} className="alert alert-warning">{note}</div>
        ))}
      </div>

      <section className="stack" style={{ gap: 10 }} aria-label="Proposed reels">
        <h2 className="section-title" style={{ margin: 0 }}>
          Proposed reels {picks.length > 0 && <span className="muted">({picks.length})</span>}
        </h2>
        {picks.length ? (
          <>
            <p className="small muted" style={{ margin: 0 }}>
              Editorial picks, not virality predictions. Choosing one opens a new run with the topic filled in; you start it.
            </p>
            {picks.map((pick, i) => (
              <ScoutPickCard key={pick.proposal_id} pick={pick} rank={i + 1} onChoose={onMake} />
            ))}
          </>
        ) : (
          <p className="muted small" style={{ margin: 0 }}>
            {active ? 'Accepted angles appear here as soon as the Scout accepts them.' : 'No angle passed the checks in this run.'}
          </p>
        )}
      </section>

      <section className="card stack" style={{ gap: 8 }} aria-label="Scout activity">
        <h2 className="section-title" style={{ margin: 0 }}>Activity</h2>
        {activity.length ? (
          <ol className="list-clean stack" style={{ gap: 6, margin: 0 }}>
            {activity.map((line) => (
              <li key={line.key} className="small" style={{ display: 'grid', gridTemplateColumns: '64px 1fr', gap: 8 }}>
                <span className="mono muted">{new Date(line.time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
                <span className={line.tone === 'muted' ? 'muted' : line.tone === 'danger' ? 'rt-error' : line.tone === 'warning' ? 'rt-warning' : undefined}>
                  {line.text}
                </span>
              </li>
            ))}
          </ol>
        ) : (
          <p className="muted small" style={{ margin: 0 }}>{active ? 'Waiting for the first step…' : 'No activity recorded.'}</p>
        )}
      </section>

      {result && result.candidates.length > 0 && (
        <details className="card">
          <summary className="section-title" style={{ cursor: 'pointer' }}>All candidates considered ({result.candidates.length})</summary>
          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table className="table">
              <thead>
                <tr><th>ID</th><th>Topic</th><th>Source</th><th>Signal</th><th>Evidence</th></tr>
              </thead>
              <tbody>
                {result.candidates.map((c) => (
                  <tr key={c.candidate_id}>
                    <td className="mono">{c.candidate_id}</td>
                    <td>
                      {c.source_urls[0] ? <a href={c.source_urls[0]} target="_blank" rel="noreferrer noopener">{c.topic}</a> : c.topic}
                      {c.research_query && <div className="muted small">keywords: {c.research_query}</div>}
                    </td>
                    <td className="small">{c.source_kind}</td>
                    <td className="small">{signalLabel(c.trend_signal) ?? '—'}</td>
                    <td className="small">{c.research_query ? evidenceLabel(c.evidence_depth) : 'a paper itself'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  );
}

export function ScoutPage() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const { data, loading, error, refetch } = useResource<Page<ScoutRunSummary>>(() => api.get('/api/v1/scouts?page=1&page_size=30'), [], 5000);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const [making, setMaking] = useState<ScoutPick | null>(null);

  const runs = data?.items ?? [];
  const selected = runId ?? runs[0]?.run_id;
  const anyActive = runs.some((r) => ACTIVE.has(r.status));

  const start = async () => {
    setStarting(true);
    setStartError(null);
    try {
      const run = await api.post<ScoutRunSummary>('/api/v1/scouts');
      await refetch();
      navigate(`/scout/${enc(run.run_id)}`);
    } catch (err) {
      setStartError(err instanceof ApiError ? err.message : 'Could not start the Scout');
    } finally {
      setStarting(false);
    }
  };

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Content Scout</h1>
          <p className="page-description">
            Finds the best next AI and technology reels from real signals: rising Wikipedia reading, recent research and
            evidence depth. It proposes angles with hooks; you choose what to make. Nothing starts by itself.
          </p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn btn-primary" onClick={start} disabled={starting || anyActive}>
            {anyActive ? 'Scout running…' : starting ? 'Starting…' : 'Start scouting'}
          </button>
        </div>
      </div>
      {startError && <div className="alert alert-danger">{startError}</div>}
      <div className="small muted">
        One run takes about 1–3 minutes and uses roughly 8–12 text-model calls plus a few OpenAlex searches (cached for the day).
      </div>

      {loading && !data ? (
        <LoadingState />
      ) : error && !data ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : !runs.length ? (
        <EmptyState title="No scout runs yet" message="Start scouting to get proposed reels with their signals and sources." />
      ) : (
        <div className="split">
          <nav className="split-list" aria-label="Scout history">
            <ul className="pick-list">
              {runs.map((r) => (
                <li key={r.run_id}>
                  <Link to={`/scout/${enc(r.run_id)}`} className={`pick${r.run_id === selected ? ' active' : ''}`}
                    aria-current={r.run_id === selected ? 'page' : undefined}>
                    <span className="pick-title">{formatTimestamp(r.created_at)}</span>
                    <span className="pick-meta row" style={{ gap: 8, alignItems: 'center' }}>
                      <StatusBadge status={r.status} pulse={ACTIVE.has(r.status)} />
                      <span className="muted">
                        {r.pick_count !== null ? `${r.pick_count} pick(s)` : formatRelative(r.created_at)}
                      </span>
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          </nav>
          <div className="split-detail">
            {selected && <ScoutRunView key={selected} runId={selected} onMake={setMaking} onChanged={refetch} />}
          </div>
        </div>
      )}

      <NewRunModal
        open={making !== null}
        onClose={() => setMaking(null)}
        initialTask={making?.angle}
        initialPillar={making?.pillar}
      />
    </div>
  );
}
