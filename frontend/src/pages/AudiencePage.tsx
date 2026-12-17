import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { api, ApiError } from '../api/client';
import { EmptyState, ErrorState, LoadingState, StatusBadge } from '../components';
import { ScoreBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import type { Page, PerformanceInsights, PerformanceVideo } from '../types';
import { formatSeconds, humanize } from '../utils/format';

export function AudiencePage() {
  const fileRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [uploadErr, setUploadErr] = useState<string | null>(null);

  const { data: insights, loading, error, refetch } = useResource<PerformanceInsights>(() => api.get('/api/v1/performance/insights'), []);
  const { data: videos, refetch: refetchVideos } = useResource<{ total: number; sufficient_data: boolean; items: PerformanceVideo[] }>(
    () => api.get('/api/v1/performance/videos'),
    [],
  );
  const { data: experiments } = useResource<{ total: number; items: Array<Record<string, any>> }>(
    () => api.get('/api/v1/performance/experiments'),
    [],
  );

  const handleUpload = async (file: File) => {
    setUploading(true);
    setUploadMsg(null);
    setUploadErr(null);
    try {
      if (file.size > 10 * 1024 * 1024) throw new Error('File exceeds the 10 MB limit.');
      const content = await file.text();
      const result = await api.post<{ imported: number; total_stored: number; linked_to_runs: number }>('/api/v1/analytics/upload', {
        filename: file.name,
        content,
        link_runs: true,
      });
      setUploadMsg(`Imported ${result.imported} rows (${result.linked_to_runs} linked to AgentOS runs). Total stored: ${result.total_stored}.`);
      await Promise.all([refetch(), refetchVideos()]);
    } catch (err) {
      setUploadErr(err instanceof ApiError || err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  if (loading && !insights) return <LoadingState label="Loading Audience Intelligence…" />;
  if (error && !insights) return <ErrorState error={error} onRetry={refetch} />;
  if (!insights) return null;

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="row">
            <h1 className="page-title">Audience Intelligence</h1>
            <StatusBadge status="partial" label="Manual analytics import" />
          </div>
          <p className="page-description">
            Connect real TikTok Studio exports to AgentOS runs. Metrics use Bayesian shrinkage and minimum-sample guards; no direct TikTok API integration exists.
          </p>
        </div>
      </div>

      <div className="grid grid-3">
        <div className="card">
          <h2 className="card-title">1. Predicted creative potential</h2>
          <p className="secondary" style={{ fontSize: 12 }}>Editorial hypothesis from AudienceIntelligence (curiosity, relevance, practical value, shareability, emotion, clarity). Never a virality prediction.</p>
        </div>
        <div className="card">
          <h2 className="card-title">2. AI evaluation score</h2>
          <p className="secondary" style={{ fontSize: 12 }}>Internal 12-dimension rubric rating from EvaluationEngine. Measures adherence to quality criteria, not actual viewer retention.</p>
        </div>
        <div className="card">
          <h2 className="card-title">3. Observed audience performance</h2>
          <p className="secondary" style={{ fontSize: 12 }}>Real views, watch time, completion, shares, saves, and follows imported from TikTok Studio CSV/JSON exports.</p>
        </div>
      </div>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Import TikTok Studio analytics (CSV / JSON, max 10 MB)</h2>
          <span className={`badge ${insights.sufficient_data ? 'badge-success' : 'badge-warning'}`}>
            {insights.total_videos}/{insights.min_sample_size} videos · {insights.sufficient_data ? 'Sufficient sample' : 'Minimum sample guard active'}
          </span>
        </div>
        <div className="row">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,.json"
            aria-label="Select TikTok analytics CSV or JSON export"
            disabled={uploading}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleUpload(file);
            }}
          />
          {uploading && <span className="secondary">Importing…</span>}
        </div>
        {uploadMsg && <div className="alert alert-info" style={{ marginTop: 10 }}>{uploadMsg}</div>}
        {uploadErr && <div className="alert alert-danger" style={{ marginTop: 10 }}>{uploadErr}</div>}
      </section>

      <div className="grid grid-4">
        <div className="card"><div className="stat-value">{insights.total_videos}</div><div className="stat-label">Imported videos</div></div>
        <div className="card"><div className="stat-value">{insights.total_views.toLocaleString()}</div><div className="stat-label">Total views</div></div>
        <div className="card"><div className="stat-value" style={{ fontSize: 18 }}>40/25/20/15</div><div className="stat-label">Retention / Shares / Follows / Saves weights</div></div>
        <div className="card"><div className="stat-value" style={{ fontSize: 18 }}>3.0 prior</div><div className="stat-label">Bayesian shrinkage · min bucket 3</div></div>
      </div>

      <div className="alert alert-info">
        {insights.notes.join(' ')}
        {' '}Pillar weight updates blend 70% editorial baseline (40% psychology / 35% AI & future / 25% science) with 30% shrunk growth share, capped at ±10 percentage points.
      </div>

      <div className="grid grid-3">
        <RankingCard title="Pillar ranking" rows={insights.pillar_ranking} />
        <RankingCard title="Hook ranking" rows={insights.hook_ranking} />
        <RankingCard title="Duration ranking" rows={insights.duration_ranking} />
      </div>

      <section className="card">
        <h2 className="card-title" style={{ marginBottom: 10 }}>Imported video performance ({videos?.total ?? 0})</h2>
        {!videos?.items.length ? (
          <EmptyState
            title="No audience analytics imported yet"
            message="Import a TikTok Studio CSV or JSON export above. AgentOS links rows to runs by run_id or title/hook similarity (≥0.72) without fabricating metrics."
          />
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Video / Topic</th>
                  <th>Views</th>
                  <th>Avg watch</th>
                  <th>Completion</th>
                  <th>Shares</th>
                  <th>Saves</th>
                  <th>Follows</th>
                  <th>Growth index</th>
                  <th>Linked run</th>
                </tr>
              </thead>
              <tbody>
                {videos.items.map((v) => (
                  <tr key={v.video_id}>
                    <td>
                      <div className="table-primary">{v.title || v.topic || v.video_id}</div>
                      <div className="muted" style={{ fontSize: 11 }}>{humanize(v.content_pillar)} · {humanize(v.hook_type)}</div>
                    </td>
                    <td className="mono">{v.views.toLocaleString()}</td>
                    <td className="mono">{formatSeconds(v.average_watch_time_seconds)}</td>
                    <td className="mono">{v.completion_rate !== null ? `${(v.completion_rate * 100).toFixed(1)}%` : '—'}</td>
                    <td className="mono">{v.shares ?? '—'}</td>
                    <td className="mono">{v.saves ?? '—'}</td>
                    <td className="mono">{v.new_followers ?? '—'}</td>
                    <td><ScoreBadge score={v.growth_index} /></td>
                    <td>
                      {v.run_id ? <Link className="mono" style={{ color: 'var(--info)', fontSize: 11 }} to={`/runs/${encodeURIComponent(v.run_id)}`}>{v.run_id.slice(0, 22)}…</Link> : <span className="muted">Unlinked</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card">
        <h2 className="card-title" style={{ marginBottom: 10 }}>Controlled experiments ({experiments?.total ?? 0})</h2>
        {!experiments?.items.length ? (
          <div className="muted" style={{ fontSize: 12 }}>No experiments defined. Create experiments via POST /api/v1/experiments; winners require every variant to reach the minimum view threshold.</div>
        ) : (
          <div className="stack" style={{ gap: 8 }}>
            {experiments.items.map((exp) => (
              <div key={exp.experiment_id} className="list-item">
                <div className="row-between">
                  <span className="table-primary">{exp.name}</span>
                  <StatusBadge status={exp.status === 'completed' ? 'approved' : 'pending'} label={exp.status} />
                </div>
                <div className="secondary" style={{ fontSize: 12, marginTop: 4 }}>{exp.conclusion || exp.hypothesis}</div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function RankingCard({ title, rows }: { title: string; rows: Array<Record<string, any>> }) {
  return (
    <div className="card">
      <h2 className="card-title" style={{ marginBottom: 10 }}>{title}</h2>
      {rows.length === 0 ? (
        <div className="muted" style={{ fontSize: 12 }}>Insufficient data (requires ≥5 videos overall and ≥3 per bucket).</div>
      ) : (
        <div className="stack" style={{ gap: 6 }}>
          {rows.map((row) => (
            <div key={row.key} className="list-item">
              <div className="row-between">
                <span className="table-primary" style={{ fontSize: 12 }}>{humanize(row.key)}</span>
                <ScoreBadge score={row.shrunk_growth_index} />
              </div>
              <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                n={row.videos} · {Number(row.views || 0).toLocaleString()} views · watch {row.avg_watch_ratio ?? '—'}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
