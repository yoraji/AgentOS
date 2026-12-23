import { useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { ApiError, api, getToken } from '../../api/client';
import { useResource } from '../../hooks/useResource';
import type {
  ChallengeKind,
  ChallengeResponse,
  ClaimRecord,
  InvestigationDetail,
  Metric,
  MetricsResponse,
  ResearchReport,
  SourceRecord,
} from '../../types/research';
import { formatDurationMs, humanize } from '../../utils/format';
import { ErrorState, LoadingState } from '../AsyncState';
import { StatusBadge } from '../StatusBadge';

const STATE_TONE: Record<string, string> = {
  complete: 'completed',
  partially_complete: 'partial',
  saturated: 'partial',
  insufficient_evidence: 'insufficient_evidence',
  contested: 'blocked',
  blocked: 'failed',
  pending_evaluation: 'pending',
  pending_research: 'pending',
  planning: 'running',
  investigating: 'running',
};

export function ResearchStateBadge({ state }: { state: string | null | undefined }) {
  if (!state) return <StatusBadge status="not_evaluated" label="Research state: not evaluated" />;
  return <StatusBadge status={STATE_TONE[state] || 'neutral'} label={humanize(state)} />;
}

/** Explicitly different from an empty value: the provider or the run never supplied it. */
export function NotStated({ what = 'Not stated by the source' }: { what?: string }) {
  return <span className="not-stated">{what}</span>;
}

function KV({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="kv">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

const VERIFICATION_LABEL: Record<string, [string, string]> = {
  independently_corroborated: ['completed', 'Independently confirmed'],
  contested: ['blocked', 'Contested'],
  single_source_support: ['partial', 'Single source'],
  unverified: ['not_evaluated', 'Answers nothing asked'],
  not_evaluated: ['not_evaluated', 'Not evaluated (no model judged it)'],
  // Runs saved before the states were split.
  corroborated: ['completed', 'Independently confirmed'],
  single_source: ['partial', 'Single source'],
};

export function VerificationBadge({ v }: { v: string }) {
  const [tone, label] = VERIFICATION_LABEL[v] || ['neutral', humanize(v)];
  return <StatusBadge status={tone} label={label} />;
}

function answersText(answers: number[]): string {
  if (!answers.length) return 'answers no research question';
  return answers.map((n) => (n === 0 ? 'the topic' : `Q${n}`)).join(', ');
}

// ── Evidence Explorer ────────────────────────────────────────────────────
export function EvidenceExplorer({
  detail,
  selectedClaim,
  onSelectClaim,
}: {
  detail: InvestigationDetail;
  selectedClaim?: string | null;
  onSelectClaim?: (label: string | null) => void;
}) {
  const [view, setView] = useState<'sources' | 'claims' | 'relations'>(selectedClaim ? 'claims' : 'sources');
  const [sourceId, setSourceId] = useState<string | null>(null);
  const [claimLocal, setClaimLocal] = useState<string | null>(selectedClaim ?? null);
  const [readFilter, setReadFilter] = useState<string>('extracted');
  const claim = claimLocal ?? selectedClaim ?? null;
  const pickClaim = (label: string | null) => {
    setClaimLocal(label);
    onSelectClaim?.(label);
    setView('claims');
  };
  const sources = useMemo(() => new Map(detail.sources.map((s) => [s.reference_id, s])), [detail.sources]);
  const claims = useMemo(() => new Map(detail.claims.map((c) => [c.label, c])), [detail.claims]);

  if (detail.legacy_report || (!detail.sources.length && detail.brief)) {
    return (
      <div className="alert alert-warning">
        This investigation was saved before per-claim records existed, so sources and claims can only be shown from the brief.
        Run it again to inspect the full evidence base.
      </div>
    );
  }
  if (!detail.sources.length) return <p className="muted">No sources yet. They appear once discovery has returned results.</p>;

  const shownSources = detail.sources.filter((s) => readFilter === 'all' || s.read_status === readFilter);
  const current = view === 'sources' ? (sourceId ? sources.get(sourceId) : null) : null;
  const currentClaim = view === 'claims' && claim ? claims.get(claim) : null;

  return (
    <div className="explorer">
      <div className="tabs" role="tablist">
        {(['sources', 'claims', 'relations'] as const).map((v) => (
          <button key={v} role="tab" aria-selected={view === v} className={`tab-btn${view === v ? ' active' : ''}`} onClick={() => setView(v)}>
            {humanize(v)} <span className="muted">({v === 'sources' ? detail.sources.length : v === 'claims' ? detail.claims.length : detail.relations.length})</span>
          </button>
        ))}
      </div>

      {view === 'sources' && (
        <div className="split">
          <div className="split-list">
            <label className="field-label" htmlFor="read-filter">Show</label>
            <select id="read-filter" className="input" value={readFilter} onChange={(e) => setReadFilter(e.target.value)}>
              <option value="extracted">Evidence extracted</option>
              <option value="unread">Found, not read</option>
              <option value="unusable">Unusable (no extractable result)</option>
              <option value="context_only">Context only (code, discussion)</option>
              <option value="all">All</option>
            </select>
            <ul className="pick-list">
              {shownSources.map((s) => (
                <li key={s.reference_id}>
                  <button type="button" className={`pick${sourceId === s.reference_id ? ' active' : ''}`} onClick={() => setSourceId(s.reference_id)}>
                    <span className="pick-title">{s.title}</span>
                    <span className="muted pick-meta">{humanize(s.kind)} · {s.provider} · {s.published?.slice(0, 4) || 'undated'}</span>
                  </button>
                </li>
              ))}
              {!shownSources.length && <li className="muted">None in this group.</li>}
            </ul>
          </div>
          <div className="split-detail">
            {current ? <SourceDetail s={current} claims={detail.claims.filter((c) => c.reference_id === current.reference_id)} onClaim={pickClaim} /> : <p className="muted">Select a source to see its evaluation and the claims taken from it.</p>}
          </div>
        </div>
      )}

      {view === 'claims' && (
        <div className="split">
          <div className="split-list">
            <ul className="pick-list">
              {detail.claims.map((c) => (
                <li key={c.label}>
                  <button type="button" className={`pick${claim === c.label ? ' active' : ''}`} onClick={() => pickClaim(c.label)}>
                    <span className="pick-title">{c.claim}</span>
                    <span className="muted pick-meta mono">{c.label} · {answersText(c.answers)}</span>
                  </button>
                </li>
              ))}
              {!detail.claims.length && <li className="muted">No claims were extracted.</li>}
            </ul>
          </div>
          <div className="split-detail">
            {currentClaim ? (
              <ClaimDetail c={currentClaim} source={sources.get(currentClaim.reference_id)} detail={detail} onClaim={pickClaim} onSource={(id) => { setSourceId(id); setView('sources'); setReadFilter('all'); }} />
            ) : (
              <p className="muted">Select a claim to see the exact passage it was taken from.</p>
            )}
          </div>
        </div>
      )}

      {view === 'relations' && (
        detail.relations.length ? (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Relation</th><th>Claim A</th><th>Claim B</th><th>Shared point</th><th>Counts?</th></tr></thead>
              <tbody>
                {detail.relations.map((r, i) => (
                  <tr key={i}>
                    <td><StatusBadge status={r.relation === 'contradicts' ? 'blocked' : 'completed'} label={humanize(r.relation)} /></td>
                    <td><button type="button" className="link-btn mono" onClick={() => pickClaim(r.a)}>{r.a}</button></td>
                    <td><button type="button" className="link-btn mono" onClick={() => pickClaim(r.b)}>{r.b}</button></td>
                    <td>{r.point || <NotStated what="No point stated" />}</td>
                    <td>{r.counted ? 'Yes' : <span className="muted">No: same team, or a claim that answers nothing</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">"Partially supports", "derived from" and "methodologically related" are not detected by the current ResearchAgent, so they never appear here.</p>
          </div>
        ) : <p className="muted">No relations between claims of different sources were found.</p>
      )}
    </div>
  );
}

function SourceDetail({ s, claims, onClaim }: { s: SourceRecord; claims: ClaimRecord[]; onClaim: (l: string) => void }) {
  const a = s.assessment;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <h3 className="detail-title">{s.title}</h3>
      <dl className="kv-grid">
        <KV label="Authors">{s.authors.length ? s.authors.join(', ') : <NotStated />}</KV>
        <KV label="Published">{s.published || <NotStated />}</KV>
        <KV label="Venue">{s.venue || <NotStated />}</KV>
        <KV label="Provider">{s.provider}</KV>
        <KV label="Identifier"><span className="mono">{s.doi ? `doi:${s.doi}` : s.reference_id}</span></KV>
        <KV label="Publication type">{humanize(s.kind)}{s.kind === 'discussion' || s.kind === 'implementation' ? ' (context only, never evidence)' : s.kind === 'reference_work' ? ' (secondary source: definitions, never independent confirmation)' : ''}</KV>
        <KV label="Relevance">{a.relevance.toFixed(2)} <span className="muted">judged by {s.relevance_judged_by === 'model' ? 'the model' : 'shared words only'}</span></KV>
        <KV label="Quality">{a.quality.toFixed(2)} <span className="muted">credibility {a.credibility.toFixed(2)} · strength {a.evidence_strength.toFixed(2)}</span></KV>
        <KV label="Methodology">{a.methodology === 'not stated' ? <NotStated what="Not recognised in the abstract" /> : a.methodology}</KV>
        <KV label="Retrieval">{humanize(s.read_status)}{s.has_abstract ? '' : ' · no abstract'}</KV>
        <KV label="Independence group">{s.independence_group ?? <NotStated what="Not evaluated (no claims read)" />}</KV>
        <KV label="Link"><a href={s.url} target="_blank" rel="noreferrer noopener">{s.url}</a></KV>
      </dl>
      <div>
        <div className="field-label">Limitations quoted</div>
        {s.limitations.length ? <ul className="plain">{s.limitations.map((l, i) => <li key={i}>“{l}”</li>)}</ul> : <p className="muted">{s.read_status === 'extracted' ? 'None found in the abstract.' : 'Not read.'}</p>}
      </div>
      <div>
        <div className="field-label">Claims from this source</div>
        {claims.length ? (
          <ul className="plain">{claims.map((c) => <li key={c.label}><button type="button" className="link-btn" onClick={() => onClaim(c.label)}><span className="mono">{c.label}</span></button> {c.claim}</li>)}</ul>
        ) : <p className="muted">No claims were taken from this source.</p>}
      </div>
    </div>
  );
}

function ClaimDetail({ c, source, detail, onClaim, onSource }: {
  c: ClaimRecord; source?: SourceRecord; detail: InvestigationDetail; onClaim: (l: string) => void; onSource: (id: string) => void;
}) {
  const related = detail.relations.filter((r) => r.a === c.label || r.b === c.label);
  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
        <span className="mono muted">{c.label}</span>
        <VerificationBadge v={c.verification} />
        <StatusBadge status={c.kind === 'background' ? 'partial' : 'neutral'} label={c.kind === 'background' ? 'Background (no result sentence)' : 'Reported finding'} />
      </div>
      <h3 className="detail-title">{c.claim}</h3>
      <div>
        <div className="field-label">Supporting passage ({c.passage_location}{c.passage_verbatim ? ', found word for word' : ''})</div>
        {c.passage_verbatim ? (
          <blockquote className="passage">{c.passage}</blockquote>
        ) : (
          <div className="alert alert-danger">The stored passage was not found word for word in the source text, so it is not shown as evidence.</div>
        )}
      </div>
      <dl className="kv-grid">
        <KV label="Source">{source ? <button type="button" className="link-btn" onClick={() => onSource(source.reference_id)}>{source.title}</button> : <span className="mono">{c.reference_id}</span>}</KV>
        <KV label="Answers">{answersText(c.answers)}</KV>
        <KV label="Stance on the topic">{c.stance ? humanize(c.stance) : <NotStated what="Not evaluated (no model judged it)" />}</KV>
        <KV label="Scope">{<NotStated what="Not evaluated: claim scope (population, conditions) is not extracted yet" />}</KV>
        <KV label="Limitations of the source">{source?.limitations.length ? source.limitations.join(' · ') : <span className="muted">None quoted</span>}</KV>
      </dl>
      <div>
        <div className="field-label">Relations</div>
        {related.length ? (
          <ul className="plain">
            {related.map((r, i) => {
              const other = r.a === c.label ? r.b : r.a;
              return <li key={i}>{humanize(r.relation)} <button type="button" className="link-btn mono" onClick={() => onClaim(other)}>{other}</button>: {r.point}{r.counted ? '' : ' (does not count)'}</li>;
            })}
          </ul>
        ) : <p className="muted">No other source confirms or contradicts this claim.</p>}
      </div>
    </div>
  );
}

// ── Report ───────────────────────────────────────────────────────────────
const CATEGORY_LABEL: Record<string, string> = {
  verified_finding: 'Verified finding: confirmed by an independent source',
  reported_finding: 'Reported finding: quoted from one source, not independently confirmed',
  background_statement: 'Background statement: no result sentence was found',
};

export function ReportView({ runId, onClaim }: { runId: string; onClaim?: (label: string) => void }) {
  const { data: r, loading, error, refetch } = useResource<ResearchReport>(() => api.get(`/api/v1/investigations/${encodeURIComponent(runId)}/report`), [runId]);
  if (loading && !r) return <LoadingState label="Building report…" />;
  if (error && !r) return <ErrorState error={error} onRetry={refetch} />;
  if (!r) return null;
  const st = r.final_status;
  const claimLink = (label: string) => (onClaim ? <button type="button" className="link-btn mono" onClick={() => onClaim(label)}>{label}</button> : <span className="mono">{label}</span>);

  const strengthTone = { established: 'completed', reported: 'partial', uncertain: 'blocked' } as const;
  const sentence = (x: { text: string; claims: string[]; strength: 'established' | 'reported' | 'uncertain' }, i: number) => (
    <li key={i} className="syn-sentence">
      <span>{x.text}</span>{' '}
      <StatusBadge status={strengthTone[x.strength]} label={humanize(x.strength)} />{' '}
      <span className="small">{x.claims.map((l, j) => <span key={l}>{j ? ', ' : ''}{claimLink(l)}</span>)}</span>
    </li>
  );
  const audit = r.audit;
  const m = r.methodology;

  return (
    <article className="report">
      <div className={`report-status ${st.research_state === 'complete' ? 'ok' : 'warn'}`} role="status">
        <div className="row" style={{ gap: 10 }}><strong>2. Research status</strong><ResearchStateBadge state={st.research_state} />
          {audit && <StatusBadge status={audit.audit_status === 'failed' ? 'failed' : audit.audit_status === 'passed' ? 'completed' : 'partial'} label={`Audit ${humanize(audit.audit_status)}`} />}
        </div>
        {st.stop_cause_text && <p className="small">{st.stop_cause_text}</p>}
        <ul className="plain">{st.reasons.map((x, i) => <li key={i}>{x}</li>)}</ul>
        {st.research_state !== 'complete' && <p className="small">This report is incomplete research. Read the unanswered questions and limitations before using it.</p>}
      </div>
      <div className="row" style={{ gap: 8 }}>
        <a className="btn btn-ghost btn-sm" href="#" onClick={(e) => { e.preventDefault(); void download(runId, 'markdown'); }}>Export Markdown</a>
        <a className="btn btn-ghost btn-sm" href="#" onClick={(e) => { e.preventDefault(); void download(runId, 'json'); }}>Export JSON</a>
      </div>

      <h2>1. Research question</h2>
      <p className="lead">{r.research_question}</p>
      {r.objectives && <p><span className="muted">Objectives: </span>{r.objectives}</p>}

      <h2>3. Direct answer</h2>
      {r.direct_answer ? (
        <>
          <p className="muted small">{r.direct_answer.note}{r.direct_answer.written_by === 'evidence_only' ? ' Quoted from the claims; no model wrote it.' : ''}</p>
          {r.direct_answer.sentences.length ? <ul className="plain">{r.direct_answer.sentences.map(sentence)}</ul>
            : <p className="alert alert-warning">No direct answer: no extracted claim answers the question.</p>}
        </>
      ) : <p className="muted">Not available for this run.</p>}

      <h2>4. Synthesis by research question</h2>
      {r.executive_synthesis && r.executive_synthesis.questions.length ? r.executive_synthesis.questions.map((q) => (
        <div key={q.number} className="syn-question">
          <h3>Q{q.number}: {q.text} <StatusBadge status={q.status === 'answered' ? 'completed' : q.status === 'contested' ? 'blocked' : 'partial'} label={humanize(q.status)} /></h3>
          {q.sentences.length ? <ul className="plain">{q.sentences.map(sentence)}</ul> : <p className="muted small">No answering evidence.</p>}
        </div>
      )) : (
        <>
          <p className="muted small">{r.executive_summary.provenance}</p>
          {r.executive_summary.text ? <blockquote className="passage">{r.executive_summary.text}</blockquote> : <NotStated what="No summary available" />}
        </>
      )}
      {r.executive_synthesis && r.executive_synthesis.rejected.length > 0 && (
        <details className="small"><summary>{r.executive_synthesis.rejected.length} drafted sentence(s) removed by the evidence check</summary>
          <ul className="plain">{r.executive_synthesis.rejected.map((x, i) => <li key={i}>“{x.text}” — <span className="muted">{x.reason}</span></li>)}</ul>
        </details>
      )}

      <h2>5. Research questions</h2>
      <ul className="plain">{r.questions.map((q) => <li key={q.number}>Q{q.number}: {q.text} <StatusBadge status={q.status === 'answered' ? 'completed' : q.status === 'contested' ? 'blocked' : q.status === 'partially_answered' ? 'partial' : 'insufficient_evidence'} label={humanize(q.status)} /> <span className="muted small">{q.reason}</span></li>)}</ul>

      <h2>6. Main findings</h2>
      {r.main_findings.length ? (
        <ol className="findings">
          {r.main_findings.map((f) => (
            <li key={f.label}>
              <div className="finding-claim">{f.claim}</div>
              <div className="muted small">{CATEGORY_LABEL[f.category]} · {claimLink(f.label)}</div>
            </li>
          ))}
        </ol>
      ) : <p className="alert alert-warning">No extracted claim answers the research question.</p>}
      {r.other_findings.length > 0 && (
        <>
          <h3>Findings on the research sub-questions</h3>
          <ul className="plain">{r.other_findings.map((f) => <li key={f.label}>{f.claim} <span className="muted small">({answersText(f.answers)} · {claimLink(f.label)})</span></li>)}</ul>
        </>
      )}

      <h2>7. Supporting evidence</h2>
      {r.main_findings.length ? (
        <ul className="plain">
          {r.main_findings.map((f) => (
            <li key={f.label} className="evidence-item">
              <div className="mono small">{f.label}</div>
              {f.passage_verbatim ? <blockquote className="passage">{f.passage}</blockquote> : <div className="alert alert-danger">Passage not found word for word; not shown as evidence.</div>}
              <div className="small">{f.source.url ? <a href={f.source.url} target="_blank" rel="noreferrer noopener">{f.source.title || f.source.url}</a> : f.source.title} <span className="muted">({humanize(f.source.kind)}, {f.source.published?.slice(0, 4) || 'undated'}, {f.passage_location} only)</span></div>
            </li>
          ))}
        </ul>
      ) : <p className="muted">None.</p>}

      <h2>8. Independent confirmations</h2>
      {r.supporting_evidence.length ? <ul className="plain">{r.supporting_evidence.map((x, i) => <li key={i}>{claimLink(x.a)} and {claimLink(x.b)}: {x.point}</li>)}</ul>
        : <p className="muted">No finding is confirmed by a second, independent team.</p>}

      <h2>9. Contradictory or qualifying evidence</h2>
      {r.contradiction_check && <p className="muted small">Contradictions were {r.contradiction_check}.</p>}
      {r.contradictory_evidence.length ? (
        <ul className="plain">
          {r.contradictory_evidence.map((x, i) => (
            <li key={i} className="contradiction">
              <div>{x.point}</div>
              <div className="small">{claimLink(x.a)} “{x.a_text}”</div>
              <div className="small">versus {claimLink(x.b)} “{x.b_text}”</div>
              <div className="muted small">Both findings are kept. No majority vote decides between them.</div>
            </li>
          ))}
        </ul>
      ) : <p className="muted">No contradiction between independent sources was found. This is not proof that none exists.</p>}

      <h2>10. Limitations and uncertainty</h2>
      <p>Confidence: {r.confidence.value != null && r.confidence.state === 'evaluated' ? <strong>{r.confidence.value.toFixed(2)}</strong> : <NotStated what="Not evaluated" />} <span className="muted small">How well the evidence answers the question (not the model's opinion).</span></p>
      <ul className="plain">{r.confidence.reasons.map((x, i) => <li key={i}>{x}</li>)}</ul>
      {(r.cannot_establish || []).length > 0 && <ul className="plain">{(r.cannot_establish || []).map((x, i) => <li key={i}><strong>Cannot establish:</strong> {x}</li>)}</ul>}
      {r.limitations.length ? <ul className="plain">{r.limitations.map((l, i) => <li key={i}>“{l.text}” {l.title && <span className="muted small">({l.title})</span>}</li>)}</ul> : <p className="muted">No limitation sentence was found in the sources read.</p>}

      <h2>11. Unanswered questions</h2>
      {r.unanswered_questions.length ? <ul className="plain">{r.unanswered_questions.map((q) => <li key={q.number}>Q{q.number}: {q.text} <StatusBadge status="insufficient_evidence" label={humanize(q.status)} /></li>)}</ul> : <p className="muted">Every research question has at least one claim answering it.</p>}

      <h2>12. Methodology and source selection</h2>
      {m ? (
        <>
          <dl className="kv-grid">
            <KV label="Answer type">{m.answer_type ? humanize(m.answer_type) : <NotStated what="Not recorded" />}</KV>
            <KV label="Required criteria">{m.required_criteria.map(humanize).join(', ') || 'All'}</KV>
            <KV label="Providers searched">{m.providers.join(', ') || 'None'} · {m.searches.length} search(es)</KV>
            <KV label="Screening">{m.screened_by === 'model' ? 'By meaning (model)' : 'By shared words only'}</KV>
            <KV label="Sources">{m.sources_found} found · {m.sources_read} read · {m.sources_rejected_or_unusable} unusable</KV>
            <KV label="Access">{m.access}</KV>
          </dl>
          <ul className="plain small">{[...m.plan_notes, ...m.selection].map((x, i) => <li key={i}>{x}</li>)}</ul>
        </>
      ) : <p className="muted">Not recorded for this run.</p>}

      <h2>13. Source bibliography</h2>
      <ol className="biblio">
        {r.bibliography.map((b, i) => (
          <li key={i}>{b.title}{b.authors?.length ? `. ${b.authors.slice(0, 4).join(', ')}${b.authors.length > 4 ? ' et al.' : ''}` : ''}{b.published ? ` (${String(b.published).slice(0, 4)})` : ''}. {b.doi ? <span className="mono">doi:{b.doi}</span> : null} {b.url && <a href={b.url} target="_blank" rel="noreferrer noopener">link</a>}</li>
        ))}
      </ol>

      <h2>14. Audit results</h2>
      {audit ? (
        <div className="stack" style={{ gap: 6 }}>
          <p className="muted small">An independent, rule-based check. It never edits the research; it can only block completion.</p>
          {audit.blocking_issues.map((x, i) => <div key={`b${i}`} className="alert alert-danger">{x}</div>)}
          {audit.warnings.map((x, i) => <div key={`w${i}`} className="alert alert-warning">{x}</div>)}
          {audit.missing_evidence.length > 0 && <div><strong>Missing evidence:</strong> {audit.missing_evidence.join('; ')}</div>}
          {audit.required_actions.length > 0 && <div><strong>Required actions:</strong> {audit.required_actions.join(' ')}</div>}
          <div className="muted small">Checks run: {audit.checks_run.join(' · ')}</div>
        </div>
      ) : <p className="muted">Not audited: this run was saved before the auditor existed.</p>}

      <h2>Agent-generated wording (not evidence)</h2>
      <p className="muted small">{r.agent_interpretations.note}</p>
      <dl className="kv-grid">
        <KV label="Title">{r.agent_interpretations.title || <NotStated what="None" />}</KV>
        <KV label="Suggested hook">{r.agent_interpretations.suggested_hook || <NotStated what="None" />}</KV>
      </dl>
    </article>
  );
}

async function download(runId: string, format: 'json' | 'markdown') {
  const res = await fetch(`/api/v1/investigations/${encodeURIComponent(runId)}/export?format=${format}`, {
    headers: { Authorization: `Bearer ${getToken() || ''}` },
  });
  if (!res.ok) return;
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${runId}.${format === 'markdown' ? 'md' : 'json'}`;
  a.click();
  URL.revokeObjectURL(url);
}

// ── Evaluation ───────────────────────────────────────────────────────────
export function MetricCard({ m }: { m: Metric }) {
  return (
    <div className={`metric-card${m.state === 'not_evaluated' ? ' not-evaluated' : ''}`}>
      <div className="metric-label">{m.label}</div>
      <div className="metric-value">{m.display}</div>
      <div className="metric-detail">{m.detail}</div>
    </div>
  );
}

export function EvaluationView({ runId }: { runId: string }) {
  const { data, loading, error, refetch } = useResource<MetricsResponse>(() => api.get(`/api/v1/investigations/${encodeURIComponent(runId)}/metrics`), [runId]);
  if (loading && !data) return <LoadingState label="Computing metrics…" />;
  if (error && !data) return <ErrorState error={error} onRetry={refetch} />;
  if (!data) return null;
  const quality = data.metrics.filter((m) => m.group === 'research_quality');
  const exec = data.metrics.filter((m) => m.group === 'execution');
  return (
    <div className="stack">
      <div className="grid grid-2">
        <div className="card">
          <div className="card-title">Technical execution</div>
          <p><StatusBadge status={data.technical.succeeded ? 'completed' : data.technical.run_status} label={data.technical.succeeded ? 'Run finished' : humanize(data.technical.run_status)} /> <span className="muted small">stop reason: {humanize(data.technical.stop_reason)}</span></p>
          {data.technical.error && <div className="alert alert-danger">{data.technical.error}</div>}
          <p className="muted small">A run that finished is not the same as research that succeeded.</p>
        </div>
        <div className="card">
          <div className="card-title">Research outcome</div>
          <p><ResearchStateBadge state={data.research.research_state} /></p>
          <ul className="plain small">{data.research.reasons.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
      </div>
      <h3 className="section-title">Research quality</h3>
      <div className="metric-grid">{quality.map((m) => <MetricCard key={m.key} m={m} />)}</div>
      <h3 className="section-title">Execution</h3>
      <div className="metric-grid">{exec.map((m) => <MetricCard key={m.key} m={m} />)}</div>
      <p className="muted small">No overall score is shown: one number would hide the failures above.</p>
    </div>
  );
}

// ── Challenge ────────────────────────────────────────────────────────────
const PRESETS: Array<{ kind: ChallengeKind; label: string; target?: 'claim' | 'source_or_claim' | 'contradiction'; research: boolean }> = [
  { kind: 'why_trust_source', label: 'Why did you trust this source?', target: 'source_or_claim', research: false },
  { kind: 'find_counter_evidence', label: 'Find evidence against this conclusion', target: 'claim', research: true },
  { kind: 'unanswered_questions', label: 'Which research questions remain unanswered?', research: false },
  { kind: 'what_would_change', label: 'What would change your conclusion?', research: false },
  { kind: 'find_independent_confirmation', label: 'Find independent confirmation', target: 'claim', research: true },
  { kind: 'investigate_contradiction', label: 'Investigate this contradiction more deeply', target: 'contradiction', research: true },
  { kind: 'methodology', label: 'Explain the methodology behind this finding', target: 'claim', research: false },
  { kind: 'investigate_open_questions', label: 'Investigate the open questions', research: true },
];

interface Exchange {
  id: number;
  question: string;
  response?: ChallengeResponse;
  error?: string;
}

export function ChallengePanel({ detail }: { detail: InvestigationDetail }) {
  const [kind, setKind] = useState<ChallengeKind>('why_trust_source');
  const [target, setTarget] = useState('');
  const [custom, setCustom] = useState('');
  const [busy, setBusy] = useState(false);
  const [log, setLog] = useState<Exchange[]>([]);
  const preset = PRESETS.find((p) => p.kind === kind);
  const finished = detail.status === 'completed';
  const contradictions = detail.relations.filter((r) => r.counted && r.relation === 'contradicts');

  const send = async (k: ChallengeKind, question: string) => {
    if (busy) return;
    setBusy(true);
    const id = Date.now();
    setLog((l) => [...l, { id, question }]);
    try {
      const body: Record<string, unknown> = { kind: k };
      if (target) body.target = target;
      if (k === 'custom_question') body.question = custom.trim();
      const res = await api.post<ChallengeResponse>(`/api/v1/investigations/${encodeURIComponent(detail.run_id)}/challenge`, body);
      setLog((l) => l.map((x) => (x.id === id ? { ...x, response: res } : x)));
      if (k === 'custom_question') setCustom('');
    } catch (err) {
      setLog((l) => l.map((x) => (x.id === id ? { ...x, error: err instanceof ApiError ? err.message : String(err) } : x)));
    } finally {
      setBusy(false);
    }
  };

  if (!finished) return <p className="muted">You can challenge the research once the investigation has finished.</p>;
  const needsTarget = preset?.target && !target && preset.target !== 'contradiction';

  return (
    <div className="challenge">
      <p className="muted small">
        Questions about the record are answered from what the run stored. Requests for more research start a new, linked
        investigation; this one is never changed.
      </p>
      <div className="chat-log" aria-live="polite">
        {log.length === 0 && <p className="muted">No challenges yet.</p>}
        {log.map((x) => (
          <div key={x.id} className="chat-turn">
            <div className="chat-q">{x.question}</div>
            {x.error && <div className="alert alert-danger">{x.error}</div>}
            {!x.response && !x.error && <div className="muted">Working…</div>}
            {x.response && <ChallengeAnswer r={x.response} />}
          </div>
        ))}
      </div>
      <form className="challenge-form" onSubmit={(e) => { e.preventDefault(); void send(kind, preset?.label || custom); }}>
        <div className="field">
          <label className="field-label" htmlFor="ch-kind">Challenge</label>
          <select id="ch-kind" className="input" value={kind} onChange={(e) => { setKind(e.target.value as ChallengeKind); setTarget(''); }}>
            {PRESETS.map((p) => <option key={p.kind} value={p.kind}>{p.label}{p.research ? ' (new research)' : ''}</option>)}
            <option value="custom_question">Ask a new research question (new research)</option>
          </select>
        </div>
        {preset?.target && preset.target !== 'contradiction' && (
          <div className="field">
            <label className="field-label" htmlFor="ch-target">{preset.target === 'claim' ? 'Claim' : 'Source or claim'}</label>
            <select id="ch-target" className="input" value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="">Choose…</option>
              {detail.claims.map((c) => <option key={c.label} value={c.label}>{c.label}: {c.claim.slice(0, 90)}</option>)}
              {preset.target === 'source_or_claim' && detail.sources.filter((s) => s.read_status === 'extracted').map((s) => <option key={s.reference_id} value={s.reference_id}>Source: {s.title.slice(0, 90)}</option>)}
            </select>
          </div>
        )}
        {preset?.target === 'contradiction' && (
          <div className="field">
            <label className="field-label" htmlFor="ch-contra">Contradiction</label>
            <select id="ch-contra" className="input" value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="">{contradictions.length ? 'The first one recorded' : 'None recorded'}</option>
              {contradictions.map((r, i) => <option key={i} value={r.a}>{r.a} vs {r.b}</option>)}
            </select>
          </div>
        )}
        {kind === 'custom_question' && (
          <div className="field">
            <label className="field-label" htmlFor="ch-q">Question</label>
            <input id="ch-q" className="input" value={custom} maxLength={400} onChange={(e) => setCustom(e.target.value)} placeholder="e.g. Does the effect hold for older adults?" />
          </div>
        )}
        <button className="btn btn-primary" type="submit" disabled={busy || Boolean(needsTarget) || (kind === 'custom_question' && custom.trim().length < 5)}>
          {busy ? 'Sending…' : 'Send challenge'}
        </button>
      </form>
    </div>
  );
}

function ChallengeAnswer({ r }: { r: ChallengeResponse }) {
  if (r.mode === 'investigation' && r.investigation) {
    return (
      <div className="chat-a">
        Started a linked follow-up investigation:{' '}
        <Link to={`/research-studio?run=${encodeURIComponent(r.investigation.run_id)}`}>{r.investigation.run_id}</Link>
        {r.investigation.objectives && <div className="muted small">Objective: {r.investigation.objectives}</div>}
      </div>
    );
  }
  const a = r.answer || {};
  if (a.explanation) return <div className="chat-a"><strong>{a.title}</strong><ul className="plain">{a.explanation.map((x: string, i: number) => <li key={i}>{x}</li>)}</ul></div>;
  if (a.questions) {
    return (
      <div className="chat-a">
        {a.questions.length ? <ul className="plain">{a.questions.map((q: any) => <li key={q.number}>Q{q.number} ({humanize(q.status)}): {q.text}</li>)}</ul> : <p>Every question is answered by independent sources.</p>}
        {a.gaps?.length > 0 && <div className="muted small">Gaps: {a.gaps.join('; ')}</div>}
      </div>
    );
  }
  if (a.points) return <div className="chat-a"><ul className="plain">{a.points.map((x: string, i: number) => <li key={i}>{x}</li>)}</ul>{a.note && <div className="muted small">{a.note}</div>}</div>;
  if (a.claim) {
    return (
      <div className="chat-a">
        <div>{a.claim.claim}</div>
        <div>Methodology: {a.methodology === 'not stated' ? <NotStated what="Not recognised in the abstract" /> : a.methodology}</div>
        {a.limitations?.length > 0 && <div>Limitations: {a.limitations.join(' · ')}</div>}
        <div className="muted small">{a.note}</div>
      </div>
    );
  }
  return <div className="chat-a"><pre className="mono small">{JSON.stringify(a, null, 2)}</pre></div>;
}

export { formatDurationMs };
