import { Link, useParams } from 'react-router-dom';
import { api } from '../api/client';
import { ErrorState, JsonViewer, LoadingState, StatusBadge } from '../components';
import { EvidenceGraphView } from '../components/EvidenceGraphView';
import { useResource } from '../hooks/useResource';
import type { ResearchDetail } from '../types';
import { formatTimestamp, humanize } from '../utils/format';

export function ResearchDetailPage() {
  const { runId = '' } = useParams();
  const { data, loading, error, refetch } = useResource<ResearchDetail>(
    () => api.get(`/api/v1/research/${encodeURIComponent(runId)}`),
    [runId],
  );

  if (loading && !data) return <LoadingState label="Loading research trace…" />;
  if (error && !data) return <ErrorState error={error} onRetry={refetch} />;
  if (!data) return null;

  const brief = data.brief;
  const metrics = data.evidence_graph?.metrics || brief.evidence_metrics;

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <Link to="/research" className="muted" style={{ fontSize: 12 }}>← Research & Evidence</Link>
          <h1 className="page-title" style={{ marginTop: 4 }}>{data.topic}</h1>
          <p className="page-description">
            <Link to={`/runs/${encodeURIComponent(runId)}`} className="mono" style={{ color: 'var(--info)' }}>{runId}</Link>
            {' · '}{formatTimestamp(data.created_at)}
          </p>
        </div>
        <div className="page-actions">
          <Link className="btn" to={`/runs/${encodeURIComponent(runId)}`}>Open Run Inspector →</Link>
        </div>
      </div>

      <div className="grid grid-4">
        <MetricCard label="Verified sources" value={data.source_count} />
        <MetricCard label="Extracted claims" value={data.claim_count} />
        <MetricCard label="Unsupported statements" value={data.unsupported_statements ?? '—'} danger={Number(data.unsupported_statements) > 0} />
        <MetricCard label="Corroborated claims" value={metrics?.corroborated_claims ?? '—'} />
      </div>

      <div className="grid grid-2">
        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>{brief.title}</h2>
          <p className="secondary">{brief.summary}</p>
          <div className="kv-grid" style={{ marginTop: 10 }}>
            <span className="kv-key">Suggested hook</span><span className="kv-val">{brief.suggested_hook}</span>
            <span className="kv-key">Audience relevance</span><span className="kv-val">{brief.audience_relevance}</span>
            <span className="kv-key">Research confidence</span><span className="kv-val">{brief.confidence}</span>
          </div>
          {(brief.confidence_reasons || []).length > 0 && (
            <ul className="secondary" style={{ paddingLeft: 18, margin: '4px 0', fontSize: 12 }}>
              {brief.confidence_reasons.map((r: string) => <li key={r}>{r}</li>)}
            </ul>
          )}
          <h3 className="field-label" style={{ marginTop: 14 }}>Content angles</h3>
          <ul className="secondary" style={{ paddingLeft: 18, margin: '4px 0' }}>
            {(brief.content_angles || []).map((a: string) => <li key={a}>{a}</li>)}
          </ul>
        </section>

        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Sources & limitations</h2>
          <ul className="list-clean">
            {(brief.sources || []).map((s: any) => (
              <li key={s.url} className="list-item">
                <a href={s.url} target="_blank" rel="noreferrer" style={{ color: 'var(--info)', fontWeight: 550 }}>{s.title}</a>
                <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>{s.published || 'n.d.'} · relevance {s.relevance}</div>
              </li>
            ))}
          </ul>
          <h3 className="field-label" style={{ marginTop: 14 }}>Documented limitations</h3>
          {(brief.limitations || []).length === 0 ? (
            <div className="alert alert-warning">No limitations reported in retrieved abstracts; avoid overstating certainty.</div>
          ) : (
            <ul className="secondary" style={{ paddingLeft: 18 }}>
              {brief.limitations.map((l: string) => <li key={l}>{l}</li>)}
            </ul>
          )}
        </section>
      </div>

      <section className="card">
        <h2 className="card-title" style={{ marginBottom: 10 }}>Claim → Evidence traceability</h2>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Verified claim</th><th>Verbatim evidence</th><th>Source</th></tr></thead>
            <tbody>
              {(brief.verified_claims || []).map((c: any, idx: number) => (
                <tr key={idx}>
                  <td className="table-primary">{c.claim}</td>
                  <td className="secondary">"{c.evidence}"</td>
                  <td><a href={c.source_url} target="_blank" rel="noreferrer" className="mono" style={{ color: 'var(--info)', fontSize: 11 }}>{shortUrl(c.source_url)}</a></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {data.evidence_graph && (
        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>EvidenceGraph</h2>
          <EvidenceGraphView graph={data.evidence_graph} />
        </section>
      )}

      <div className="grid grid-2">
        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>QualityAgent statement verdicts</h2>
          {data.claim_checks.length === 0 ? <div className="muted">No claim checks recorded.</div> : (
            <div className="stack" style={{ gap: 8 }}>
              {data.claim_checks.map((c, idx) => (
                <div key={idx} className="list-item">
                  <div className="row-between">
                    <StatusBadge status={c.supported ? 'approved' : 'blocked'} label={c.supported ? 'Supported' : 'Unsupported'} />
                    <span className="mono muted" style={{ fontSize: 10.5 }}>{shortUrl(c.matched_source_url)}</span>
                  </div>
                  <div style={{ marginTop: 6, fontSize: 12.5 }}>{c.sentence}</div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>{c.note}</div>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="card">
          <h2 className="card-title" style={{ marginBottom: 10 }}>Script beats using this research</h2>
          {data.script_beats.length === 0 ? <div className="muted">No script beats recorded.</div> : (
            <div className="stack" style={{ gap: 8 }}>
              {data.script_beats.map((b, idx) => (
                <div key={idx} className="list-item">
                  <span className="badge badge-accent">Beat {idx + 1} · {humanize(b.beat_type)}</span>
                  <p style={{ margin: '6px 0 0' }}>{b.narration}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function MetricCard({ label, value, danger = false }: { label: string; value: number | string; danger?: boolean }) {
  return (
    <div className="card">
      <div className="stat-value" style={danger ? { color: 'var(--danger)' } : undefined}>{value}</div>
      <div className="stat-label">{label}</div>
    </div>
  );
}

function shortUrl(url: string | null | undefined): string {
  if (!url) return '—';
  return url.replace(/^https?:\/\/(www\.)?/, '');
}
