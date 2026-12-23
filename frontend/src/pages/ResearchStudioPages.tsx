import { useMemo, useState, type CSSProperties, type ReactNode } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { ApiError, api } from '../api/client';
import { EmptyState, ErrorState, LoadingState, Pagination, StatusBadge } from '../components';
import { QuestionBoard, ResearchTimeline, StageStrip } from '../components/studio/Monitor';
import { ResearchGraph } from '../components/studio/ResearchGraph';
import { ChallengePanel, EvaluationView, EvidenceExplorer, MetricCard, ReportView, ResearchStateBadge } from '../components/studio/Sections';
import { useResource } from '../hooks/useResource';
import { useRunEvents } from '../hooks/useRunEvents';
import type { Page } from '../types';
import type { CompareResponse, InvestigationDetail, InvestigationSummary } from '../types/research';
import { formatDurationMs, formatTimestamp, humanize } from '../utils/format';

const ACTIVE = new Set(['created', 'queued', 'running', 'cancelling']);
// The run stopped because a provider was unavailable; the evidence was kept and the run can be resumed.
const PENDING = new Set(['pending_evaluation', 'pending_research']);

function ResumeButton({ runId }: { runId: string }) {
  const navigate = useNavigate();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const resume = async () => {
    setBusy(true);
    setError(null);
    try {
      const child = await api.post<InvestigationSummary>(`/api/v1/investigations/${enc(runId)}/resume`);
      navigate(`/research-studio?run=${enc(child.run_id)}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
      setBusy(false);
    }
  };
  return (
    <span className="row" style={{ gap: 8 }}>
      {error && <span role="alert" className="small">{error}</span>}
      <button type="button" className="btn btn-primary btn-sm" onClick={() => void resume()} disabled={busy}>
        {busy ? 'Resuming…' : 'Resume investigation'}
      </button>
    </span>
  );
}
const EXAMPLES = [
  'Does social media negatively affect teen mental health?',
  'Is intermittent fasting better than calorie restriction for weight loss?',
  'Do microplastics in drinking water harm human health?',
];
const enc = encodeURIComponent;

function StudioHeader({ title, description, actions }: { title: string; description: string; actions?: ReactNode }) {
  return (
    <header className="studio-hero">
      <div className="studio-hero-glow" aria-hidden="true" />
      <div className="studio-hero-body">
        <div className="studio-kicker"><span className="studio-kicker-dot" aria-hidden="true" />AgentOS · Research Studio</div>
        <h1 className="page-title studio-title">{title}</h1>
        <p className="page-description">{description}</p>
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}

function RunStatusLine({ inv }: { inv: InvestigationSummary }) {
  return (
    <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
      <StatusBadge status={inv.status} pulse={ACTIVE.has(inv.status)} />
      {inv.status === 'completed' ? <ResearchStateBadge state={inv.research_state} /> : null}
      {inv.current_stage && ACTIVE.has(inv.status) && <span className="muted small">stage: {humanize(inv.current_stage)}</span>}
      <span className="muted small mono">{inv.run_id}</span>
      {inv.parent_run_id && <span className="small">follow-up of <Link to={`/investigations/${enc(inv.parent_run_id)}`} className="mono">{inv.parent_run_id}</Link></span>}
    </div>
  );
}

// ── Research Console ─────────────────────────────────────────────────────
export function ResearchConsolePage() {
  const [params, setParams] = useSearchParams();
  const runId = params.get('run');
  const [subject, setSubject] = useState('');
  const [objectives, setObjectives] = useState('');
  const [budget, setBudget] = useState(8);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const trimmed = subject.trim();
  const valid = trimmed.length >= 5 && trimmed.length <= 400 && objectives.length <= 1000;

  const submit = async () => {
    if (!valid || submitting) return;
    setSubmitting(true);
    setFormError(null);
    try {
      const inv = await api.post<InvestigationSummary>('/api/v1/investigations', {
        subject: trimmed,
        objectives: objectives.trim() || null,
        max_react_iterations: budget,
      });
      setParams({ run: inv.run_id });
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="stack studio">
      <StudioHeader title="Research Console" description="Submit a research subject and follow the ResearchAgent's investigation as it happens." />
      <div className="console-grid">
        <form className="card console-form" onSubmit={(e) => { e.preventDefault(); void submit(); }} noValidate>
          <div className="field">
            <label className="field-label" htmlFor="subject">Research subject</label>
            <textarea id="subject" className="textarea" rows={2} maxLength={400} value={subject} onChange={(e) => setSubject(e.target.value)}
              placeholder="e.g. Does social media negatively affect mental health?" aria-invalid={subject.length > 0 && !valid} aria-describedby="subject-help" />
            <div id="subject-help" className="field-help">{trimmed.length}/400 · at least 5 characters</div>
            <div className="example-chips" aria-label="Example subjects">
              {EXAMPLES.map((ex) => (
                <button key={ex} type="button" className="example-chip" onClick={() => setSubject(ex)}>{ex}</button>
              ))}
            </div>
          </div>
          <div className="field">
            <label className="field-label" htmlFor="objectives">Objectives <span className="muted">(optional)</span></label>
            <textarea id="objectives" className="textarea" rows={3} maxLength={1000} value={objectives} onChange={(e) => setObjectives(e.target.value)}
              placeholder="e.g. Investigate supporting and opposing evidence, causality and methodological limitations." />
            <div className="field-help">Given to the agent to shape its research questions.</div>
          </div>
          <div className="field">
            <label className="field-label budget-label" htmlFor="budget">Research budget: <span className="budget-value">{budget}</span> tool calls</label>
            <input id="budget" type="range" min={2} max={10} value={budget} onChange={(e) => setBudget(Number(e.target.value))}
              style={{ '--fill': `${((budget - 2) / 8) * 100}%` } as CSSProperties} />
            <div className="budget-scale" aria-hidden="true"><span>2 · quick</span><span>6</span><span>10 · deep</span></div>
            <div className="field-help">The only depth setting the ResearchAgent supports (2-10). Wall-clock limit 240 s, at most 12 searches.</div>
          </div>
          {formError && <div className="alert alert-danger" role="alert">{formError}</div>}
          <button className="btn btn-primary btn-lg btn-launch" type="submit" disabled={!valid || submitting}>
            {submitting ? 'Starting…' : 'Start Investigation'}
          </button>
          <p className="muted small">Runs on the configured cloud model. Domain or strategy options are not offered because the backend has none.</p>
        </form>
        <div className="console-live">
          {runId ? <LiveInvestigation runId={runId} /> : (
            <div className="launchpad">
              <div className="launchpad-orb" aria-hidden="true"><span /><span /><span /></div>
              <EmptyState title="No investigation selected" message="Start an investigation, or open one from the Investigations history." />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function LiveInvestigation({ runId }: { runId: string }) {
  const { events, mode, finished } = useRunEvents(runId);
  const { data: inv, error, refetch } = useResource<InvestigationSummary>(
    () => api.get(`/api/v1/investigations/${enc(runId)}`), [runId, finished], finished ? undefined : 3000,
  );
  const [cancelError, setCancelError] = useState<string | null>(null);
  const { data: detail } = useResource<InvestigationDetail | null>(
    () => (finished ? api.get(`/api/v1/investigations/${enc(runId)}`) : Promise.resolve(null)), [runId, finished],
  );
  if (error && !inv) return <ErrorState error={error} onRetry={refetch} />;
  if (!inv) return <LoadingState label="Loading investigation…" />;

  const cancel = async () => {
    setCancelError(null);
    try {
      await api.post(`/api/v1/investigations/${enc(runId)}/cancel`);
      await refetch();
    } catch (err) {
      setCancelError(err instanceof ApiError ? err.message : String(err));
    }
  };

  return (
    <div className="stack">
      <div className="card inv-card">
        <div className="row-between" style={{ gap: 12, flexWrap: 'wrap' }}>
          <div className="stack" style={{ gap: 6 }}>
            <h2 className="inv-subject">{inv.subject}</h2>
            <RunStatusLine inv={inv} />
          </div>
          <div className="row" style={{ gap: 8 }}>
            <span className={`live-pill live-${mode}`} title="Live connection"><span className="live-dot" aria-hidden="true" />{mode === 'connected' ? 'Live' : mode === 'polling' ? 'Polling every 2 s' : mode === 'finished' ? 'Finished' : humanize(mode)}</span>
            {ACTIVE.has(inv.status) && <button type="button" className="btn btn-danger btn-sm" onClick={() => void cancel()} disabled={inv.cancel_requested}>{inv.cancel_requested ? 'Cancelling…' : 'Cancel'}</button>}
            {inv.status === 'completed' && <Link className="btn btn-primary btn-sm" to={`/investigations/${enc(runId)}?tab=report`}>Open report</Link>}
          </div>
        </div>
        {cancelError && <div className="alert alert-danger">{cancelError}</div>}
        {inv.status === 'failed' && <div className="alert alert-danger">Investigation failed: {inv.error}</div>}
      </div>
      <StageStrip events={events} />
      <div className="card">
        <div className="card-title">Research questions</div>
        <QuestionBoard events={events} final={detail?.questions} />
      </div>
      <div className="card">
        <div className="card-title">Investigation timeline</div>
        <ResearchTimeline events={events} emptyMessage="Waiting for the first event…" />
      </div>
    </div>
  );
}

// ── Investigations (history) ─────────────────────────────────────────────
export function InvestigationsPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [picked, setPicked] = useState<string[]>([]);
  const q = new URLSearchParams({ page: String(page), page_size: '20', ...(search ? { search } : {}) }).toString();
  const { data, loading, error, refetch } = useResource<Page<InvestigationSummary>>(() => api.get(`/api/v1/investigations?${q}`), [q], 5000);
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));

  return (
    <div className="stack studio">
      <StudioHeader
        title="Investigations"
        description="Every investigation is stored with its timeline, evidence and report. Select two to compare them."
        actions={<>
          <button type="button" className="btn btn-ghost" disabled={picked.length !== 2} onClick={() => navigate(`/investigations/compare?a=${enc(picked[0])}&b=${enc(picked[1])}`)}>Compare selected ({picked.length}/2)</button>
          <Link className="btn btn-primary" to="/research-studio">New investigation</Link>
        </>}
      />
      <div className="toolbar">
        <input className="input search-input" type="search" placeholder="Search subjects or IDs…" aria-label="Search investigations" value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} />
      </div>
      {loading && !data ? <LoadingState /> : error && !data ? <ErrorState error={error} onRetry={refetch} /> : !data || !data.items.length ? (
        <EmptyState title="No investigations yet" message="Start one in the Research Console." action={<Link className="btn btn-primary" to="/research-studio">Research Console</Link>} />
      ) : (
        <>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr><th aria-label="Select" /><th>Subject</th><th>Status</th><th>Research state</th><th>Created</th><th>Completed</th><th>Duration</th><th>Sources</th><th>Claims</th><th>Unanswered</th></tr>
              </thead>
              <tbody>
                {data.items.map((r) => (
                  <tr key={r.run_id}>
                    <td><input type="checkbox" aria-label={`Select ${r.subject} for comparison`} checked={picked.includes(r.run_id)} onChange={() => toggle(r.run_id)} /></td>
                    <td>
                      <Link to={`/investigations/${enc(r.run_id)}`} className="table-primary">{r.subject}</Link>
                      <div className="muted small mono">{r.run_id}{r.follow_up_kind ? ` · follow-up: ${humanize(r.follow_up_kind)}` : ''}</div>
                    </td>
                    <td><StatusBadge status={r.status} pulse={ACTIVE.has(r.status)} /></td>
                    <td>{r.status === 'completed' ? <ResearchStateBadge state={r.research_state} /> : <span className="muted">—</span>}</td>
                    <td>{formatTimestamp(r.created_at)}</td>
                    <td>{formatTimestamp(r.completed_at)}</td>
                    <td className="mono">{formatDurationMs(r.duration_ms)}</td>
                    <td className="mono">{r.source_count ?? '—'}</td>
                    <td className="mono">{r.claim_count ?? '—'}</td>
                    <td className="mono">{r.open_question_count ?? '—'}</td>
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

// ── One investigation ────────────────────────────────────────────────────
const TABS = ['timeline', 'questions', 'report', 'evidence', 'graph', 'evaluation', 'challenge'] as const;
type Tab = (typeof TABS)[number];

export function InvestigationPage() {
  const { runId = '' } = useParams();
  return <InvestigationWorkspace runId={runId} />;
}

function InvestigationWorkspace({ runId, only }: { runId: string; only?: Tab }) {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const tab = (only || (TABS.includes(params.get('tab') as Tab) ? params.get('tab') : 'timeline')) as Tab;
  const claim = params.get('claim');
  const { events, finished } = useRunEvents(runId);
  const { data: d, loading, error, refetch } = useResource<InvestigationDetail>(
    () => api.get(`/api/v1/investigations/${enc(runId)}`), [runId, finished], finished ? undefined : 3000,
  );
  const go = (t: Tab, extra: Record<string, string> = {}) => {
    const next = new URLSearchParams(params);
    next.set('tab', t);
    Object.entries(extra).forEach(([k, v]) => next.set(k, v));
    if (!extra.claim) next.delete('claim');
    setParams(next);
  };
  if (loading && !d) return <LoadingState label="Loading investigation…" />;
  if (error && !d) return <ErrorState error={error} onRetry={refetch} />;
  if (!d) return null;
  const openClaim = (label: string) => (only ? navigate(`/research-studio/evidence?run=${enc(runId)}&claim=${enc(label)}`) : go('evidence', { claim: label }));

  return (
    <div className={only ? 'stack' : 'stack studio'}>
      {!only && (
        <div className="card inv-card">
          <div className="studio-kicker">Investigation</div>
          <h1 className="inv-subject">{d.subject}</h1>
          {d.objectives && <p className="muted">Objectives: {d.objectives}</p>}
          <RunStatusLine inv={d} />
          <div className="inv-stats">
            <span>Created {formatTimestamp(d.created_at)}</span>
            <span>Duration {formatDurationMs(d.duration_ms)}</span>
            <span>{d.source_count ?? '—'} sources</span>
            <span>{d.claim_count ?? '—'} claims</span>
            <span>{d.open_question_count ?? '—'} unanswered question(s)</span>
            <span>Budget {d.max_react_iterations ?? '—'} tool calls</span>
          </div>
          {d.status === 'completed' && PENDING.has(d.research_state || '') ? (
            <div className="alert alert-warning row-between" style={{ gap: 12, flexWrap: 'wrap' }}>
              <span>Paused, not judged: <strong>{humanize(d.research_state)}</strong>. {d.state_reasons[0]}</span>
              <ResumeButton runId={d.run_id} />
            </div>
          ) : d.status === 'completed' && d.research_state !== 'complete' && (
            <div className="alert alert-warning">Research finished as <strong>{humanize(d.research_state)}</strong>: {d.state_reasons[0]}</div>
          )}
          {d.children.length > 0 && (
            <div className="small">Follow-ups: {d.children.map((c) => <Link key={c.run_id} to={`/investigations/${enc(c.run_id)}`} className="mono" style={{ marginRight: 8 }}>{humanize(c.follow_up_kind)} · {c.run_id.slice(0, 15)}</Link>)}</div>
          )}
        </div>
      )}
      {!only && (
        <div className="tabs" role="tablist" aria-label="Investigation sections">
          {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} className={`tab-btn${tab === t ? ' active' : ''}`} onClick={() => go(t)}>{humanize(t)}</button>)}
        </div>
      )}
      <div role="tabpanel">
        {tab === 'timeline' && (<><StageStrip events={events} /><div className="card"><ResearchTimeline events={events} /></div></>)}
        {tab === 'questions' && (
          <div className="card">
            <QuestionBoard events={events} final={d.questions} onSelect={(q) => q.claim_labels[0] && openClaim(q.claim_labels[0])} />
            {d.questions.length > 0 && <p className="muted small">Select a question to inspect the first claim answering it. Status rules: answered = two independent sources; partially answered = one source or team; contested = contradicted by an independent source; insufficient evidence = searched, nothing found.</p>}
          </div>
        )}
        {tab === 'report' && (d.status === 'completed' ? <ReportView runId={runId} onClaim={openClaim} /> : <EmptyState title="No report yet" message={`The report is built when the investigation finishes (status: ${humanize(d.status)}).`} />)}
        {tab === 'evidence' && <div className="card"><EvidenceExplorer key={claim || 'x'} detail={d} selectedClaim={claim} /></div>}
        {tab === 'graph' && <div className="card"><ResearchGraph detail={d} onOpenClaim={openClaim} /></div>}
        {tab === 'evaluation' && (d.status === 'completed' ? <EvaluationView runId={runId} /> : <EmptyState title="Not evaluated yet" message="Metrics are computed from the finished investigation." />)}
        {tab === 'challenge' && <div className="card"><ChallengePanel detail={d} /></div>}
      </div>
    </div>
  );
}

// ── Section pages reachable from the navigation ──────────────────────────
const SECTION_INFO: Record<'evidence' | 'graph' | 'evaluation', [string, string]> = {
  evidence: ['Evidence Explorer', 'Inspect sources, claims, verbatim passages and the relations between them.'],
  graph: ['Research Graph', 'The investigation\'s EvidenceGraph, with research questions linked by the claims that answer them.'],
  evaluation: ['Research Evaluation', 'Measured research quality and execution. Unmeasured values are marked Not evaluated.'],
};

export function StudioSectionPage({ section }: { section: 'evidence' | 'graph' | 'evaluation' }) {
  const [params, setParams] = useSearchParams();
  const { data, loading, error, refetch } = useResource<Page<InvestigationSummary>>(() => api.get('/api/v1/investigations?page_size=100'), []);
  const done = useMemo(() => (data?.items || []).filter((i) => i.status === 'completed'), [data]);
  const runId = params.get('run') || done[0]?.run_id || '';
  const [title, desc] = SECTION_INFO[section];
  return (
    <div className="stack studio">
      <StudioHeader title={title} description={desc} actions={section === 'evaluation' ? <Link className="btn btn-ghost" to="/investigations">Compare runs</Link> : undefined} />
      {loading && !data ? <LoadingState /> : error && !data ? <ErrorState error={error} onRetry={refetch} /> : !done.length ? (
        <EmptyState title="No finished investigation" message="Finish an investigation in the Research Console first." action={<Link className="btn btn-primary" to="/research-studio">Research Console</Link>} />
      ) : (
        <>
          <div className="toolbar">
            <label className="field-label" htmlFor="pick-run">Investigation</label>
            <select id="pick-run" className="input" value={runId} onChange={(e) => setParams({ run: e.target.value })}>
              {done.map((i) => <option key={i.run_id} value={i.run_id}>{i.subject} · {formatTimestamp(i.created_at)}</option>)}
            </select>
            <Link className="btn btn-ghost btn-sm" to={`/investigations/${enc(runId)}`}>Open investigation</Link>
          </div>
          {runId && <InvestigationWorkspace key={runId} runId={runId} only={section} />}
        </>
      )}
    </div>
  );
}

// ── Compare ──────────────────────────────────────────────────────────────
export function ComparePage() {
  const [params] = useSearchParams();
  const a = params.get('a') || '';
  const b = params.get('b') || '';
  const { data, loading, error, refetch } = useResource<CompareResponse>(() => api.get(`/api/v1/investigations/compare?a=${enc(a)}&b=${enc(b)}`), [a, b]);
  return (
    <div className="stack studio">
      <StudioHeader title="Compare investigations" description="Same metrics, side by side. Improved, deteriorated and unresolved are judged per metric; there is no overall score." />
      {loading && !data ? <LoadingState /> : error && !data ? <ErrorState error={error} onRetry={refetch} /> : data && (
        <>
          <div className="grid grid-2">
            {[data.a, data.b].map((x, i) => (
              <div key={i} className="card">
                <div className="field-label">{i === 0 ? 'A (baseline)' : 'B'}</div>
                <Link to={`/investigations/${enc(x.run_id)}`} className="mono small">{x.run_id}</Link>
                <p><ResearchStateBadge state={x.research_state} /> <span className="muted small">run {humanize(x.run_status)}</span></p>
              </div>
            ))}
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Metric</th><th>A</th><th>B</th><th>Change</th></tr></thead>
              <tbody>
                {data.metrics.map((m) => (
                  <tr key={m.key}>
                    <td>{m.label}</td>
                    <td className={m.a.state === 'not_evaluated' ? 'muted' : 'mono'}>{m.a.display}</td>
                    <td className={m.b.state === 'not_evaluated' ? 'muted' : 'mono'}>{m.b.display}</td>
                    <td>{m.change ? <StatusBadge status={m.change === 'improved' ? 'completed' : m.change === 'deteriorated' ? 'failed' : 'neutral'} label={humanize(m.change)} /> : <span className="muted">Not comparable</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="card">
            <div className="card-title">Still unresolved in B</div>
            {data.unresolved_in_b.length ? <ul className="plain">{data.unresolved_in_b.map((q) => <li key={q.number}>Q{q.number} ({humanize(q.status)}): {q.text}</li>)}</ul> : <p className="muted">Nothing unresolved.</p>}
          </div>
        </>
      )}
    </div>
  );
}

// ── Settings ─────────────────────────────────────────────────────────────
function ProviderHealthCell({ health }: { health?: Record<string, any> | null }) {
  if (!health) return <span className="muted">No calls since start</span>;
  const err = health.last_error;
  return (
    <span>
      {health.calls} call(s), {health.failures} failed
      {health.cooling_down_seconds > 0 && <> · <span className="badge badge-warning">tried last for {Math.ceil(health.cooling_down_seconds)} s</span></>}
      {err && <div className="muted">last error: {humanize(err.category)}{err.status ? ` (HTTP ${err.status})` : ''}</div>}
    </span>
  );
}

export function StudioSettingsPage() {
  const { data, loading, error, refetch } = useResource<Array<Record<string, any>>>(() => api.get('/api/v1/system/providers'), []);
  return (
    <div className="stack studio">
      <StudioHeader title="Settings" description="Read-only. Providers and keys are configured in .env; the browser never edits them." />
      <div className="card">
        <div className="card-title">Model providers</div>
        {loading && !data ? <LoadingState /> : error && !data ? <ErrorState error={error} onRetry={refetch} /> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Provider</th><th>Text model role</th><th>Availability</th><th>Health</th><th>Models</th><th>Key</th></tr></thead>
              <tbody>{(data || []).map((p, i) => (
                <tr key={i}>
                  <td>{p.name}</td>
                  <td>{p.text_chain_role ? humanize(p.text_chain_role) : p.configured ? 'Yes' : 'No'}</td>
                  <td>{humanize(p.availability)}</td>
                  <td className="small"><ProviderHealthCell health={p.health} /></td>
                  <td className="mono small">{p.models ? Object.entries(p.models).map(([k, v]) => `${k}: ${v}`).join(' · ') : '—'}</td>
                  <td>{p.api_key ? 'Set (hidden)' : 'Not set'}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </div>
      <div className="card">
        <div className="card-title">Research limits (fixed in code)</div>
        <ul className="plain">
          <li>Tool calls per investigation: 2-10, chosen per investigation in the Research Console.</li>
          <li>Wall clock: 240 s. Searches: at most 12 per run, 4 per call. Per search 15 s, per discover call 35 s.</li>
          <li>Search cache: <span className="mono">DISCOVERY_CACHE_HOURS</span> in .env.</li>
          <li>Fallback text models: <span className="mono">LLM_FALLBACK_PROVIDERS</span> in .env (for example <span className="mono">mistral,groq,openrouter</span>). They take over when the main provider refuses the location, is down, or is rate-limited; an invalid request is never moved.</li>
        </ul>
        <p className="muted small">More system details: <Link to="/system">System Administration</Link>.</p>
      </div>
    </div>
  );
}

export { MetricCard };
