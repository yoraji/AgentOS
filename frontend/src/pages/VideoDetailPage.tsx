import { useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, JsonViewer, LoadingState, StatusBadge, VideoPlayer, type VideoPlayerHandle } from '../components';
import { AuthenticatedImage } from '../components/Media';
import { ScoreBadge } from '../components/StatusBadge';
import { useResource } from '../hooks/useResource';
import type { VideoComparison, VideoDetail } from '../types';
import { formatSeconds, formatTimestamp, humanize } from '../utils/format';

export function VideoDetailPage() {
  const { videoId = '' } = useParams();
  const encoded = encodeURIComponent(videoId);
  const playerRef = useRef<VideoPlayerHandle>(null);
  const [compareWith, setCompareWith] = useState('');
  const [tab, setTab] = useState<'scenes' | 'script' | 'transcript' | 'assets'>('scenes');

  const { data: video, loading, error, refetch } = useResource<VideoDetail>(
    () => api.get(`/api/v1/videos/${encoded}`),
    [encoded],
  );
  const { data: comparison, loading: compareLoading, error: compareError } = useResource<VideoComparison | null>(
    () => (compareWith ? api.get(`/api/v1/videos/${encoded}/compare?candidate=${encodeURIComponent(compareWith)}`) : Promise.resolve(null)),
    [encoded, compareWith],
  );

  if (loading && !video) return <LoadingState label="Loading video workspace…" />;
  if (error && !video) return <ErrorState error={error} onRetry={refetch} />;
  if (!video) return null;

  const otherVersions = video.versions.filter((v) => v.video_id !== video.video_id);

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <Link to="/studio" className="muted" style={{ fontSize: 12 }}>← Creative Studio</Link>
          <div className="row" style={{ marginTop: 4 }}>
            <h1 className="page-title">{video.title}</h1>
            <span className="badge badge-accent">v{video.version}</span>
            <StatusBadge status={video.evaluation_status} />
            <StatusBadge status={video.approval_status} />
          </div>
          <p className="page-description">{video.topic} · <Link to={`/runs/${encodeURIComponent(video.run_id)}`} className="mono" style={{ color: 'var(--info)' }}>{video.run_id}</Link></p>
        </div>
        <div className="page-actions">
          <Link className="btn" to={`/evaluations?video_id=${encodeURIComponent(video.video_id)}`}>
            Evaluation reports ({video.evaluations.length})
          </Link>
        </div>
      </div>

      <div className="grid grid-2">
        <VideoPlayer ref={playerRef} src={video.stream_url} downloadName={`${video.video_id}.mp4`} />
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 12 }}>Media & production metadata</h2>
          <div className="kv-grid">
            <span className="kv-key">Resolution</span><span className="kv-val">{video.width && video.height ? `${video.width}×${video.height}` : 'Not probed yet'}</span>
            <span className="kv-key">Frame rate</span><span className="kv-val">{video.fps ? `${video.fps} fps` : '—'}</span>
            <span className="kv-key">Duration</span><span className="kv-val">{formatSeconds(video.duration_seconds)}</span>
            <span className="kv-key">Created</span><span className="kv-val">{formatTimestamp(video.created_at)}</span>
            <span className="kv-key">Image provider</span><span className="kv-val">{video.image_provider || '—'}</span>
            <span className="kv-key">TTS provider</span><span className="kv-val">{video.tts_provider || '—'}</span>
            <span className="kv-key">Poster</span>
            <span className="kv-val" style={{ maxWidth: 140 }}><AuthenticatedImage src={video.poster_url} alt="Poster" /></span>
          </div>
        </div>
      </div>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Version comparison</h2>
          <div className="row">
            <select
              className="select"
              style={{ width: 'auto' }}
              aria-label="Select version to compare"
              value={compareWith}
              onChange={(e) => setCompareWith(e.target.value)}
            >
              <option value="">Select another version…</option>
              {otherVersions.map((v) => (
                <option key={v.video_id} value={v.video_id}>Compare with v{v.version} ({v.evaluation_status})</option>
              ))}
            </select>
          </div>
        </div>
        {otherVersions.length === 0 && (
          <div className="muted" style={{ fontSize: 12 }}>
            Only one version exists. Create a selective revision in the <Link to="/improvements" style={{ color: 'var(--info)' }}>Improvement Center</Link> to compare versions side-by-side.
          </div>
        )}
        {compareWith && compareLoading && <LoadingState label="Comparing versions…" />}
        {compareWith && compareError && <ErrorState error={compareError} />}
        {comparison && <ComparisonView comparison={comparison} />}
      </section>

      <div className="tabs" role="tablist">
        {(['scenes', 'script', 'transcript', 'assets'] as const).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} className={`tab-btn${tab === t ? ' active' : ''}`} onClick={() => setTab(t)}>
            {humanize(t)}
          </button>
        ))}
      </div>

      {tab === 'scenes' && (
        <div className="stack">
          {video.scenes.length === 0 && <EmptyState title="No scene metadata available" />}
          {video.scenes.map((scene) => (
            <div className="card" key={scene.scene_index}>
              <div className="grid grid-2">
                <div style={{ maxWidth: 200 }}>
                  <AuthenticatedImage src={scene.image_url} alt={`Scene ${scene.scene_index + 1}`} />
                </div>
                <div>
                  <div className="row-between" style={{ marginBottom: 8 }}>
                    <div className="row">
                      <span className="badge badge-accent">Scene {scene.scene_index + 1} · {humanize(scene.beat_type)}</span>
                      {scene.reused_image && <span className="badge badge-neutral">Reused image</span>}
                      {scene.reused_audio && <span className="badge badge-neutral">Reused audio</span>}
                    </div>
                    {scene.start_seconds !== null && scene.start_seconds !== undefined && (
                      <button
                        className="btn btn-sm"
                        onClick={() => playerRef.current?.seekTo(scene.start_seconds || 0)}
                      >
                        ▶ Jump to {formatSeconds(scene.start_seconds)}
                      </button>
                    )}
                  </div>
                  <div className="kv-grid">
                    <span className="kv-key">Window</span>
                    <span className="kv-val">
                      {scene.start_seconds !== null && scene.start_seconds !== undefined
                        ? `${formatSeconds(scene.start_seconds)} → ${formatSeconds(scene.end_seconds)} (${formatSeconds(scene.duration_seconds)})`
                        : `${scene.duration_seconds}s (estimated)`}
                    </span>
                    <span className="kv-key">Motion / transition</span>
                    <span className="kv-val">{scene.motion_profile || 'dynamic'} / {scene.transition || 'cut'}</span>
                    <span className="kv-key">Narration</span><span className="kv-val">{scene.narration}</span>
                    <span className="kv-key">Caption</span><span className="kv-val">{scene.caption}</span>
                    <span className="kv-key">Visual prompt</span><span className="kv-val muted" style={{ fontSize: 12 }}>{scene.visual_prompt}</span>
                  </div>
                  {scene.weaknesses.length > 0 && (
                    <div style={{ marginTop: 10 }}>
                      <div className="field-label" style={{ marginBottom: 4 }}>Scene weaknesses</div>
                      {scene.weaknesses.map((w: any) => (
                        <div key={w.weakness_id} className="alert alert-warning" style={{ marginBottom: 4 }}>
                          [{w.severity}] {w.description} → {w.recommended_correction}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {tab === 'script' && (
        <div className="card">
          <JsonViewer value={video.script || { message: 'No script available' }} maxHeight={600} />
        </div>
      )}

      {tab === 'transcript' && (
        <div className="card">
          {video.transcript ? (
            <>
              <p className="secondary">{video.transcript.text}</p>
              <JsonViewer value={video.transcript.segments || []} />
            </>
          ) : (
            <EmptyState
              title="No speech transcript available"
              message="Offline videos use an ambient pad without speech, or no ASR backend (CREATIVE_ASR_MODEL) is configured. Transcription is never fabricated."
            />
          )}
        </div>
      )}

      {tab === 'assets' && (
        <div className="card">
          {video.assets_manifest ? <JsonViewer value={video.assets_manifest} /> : <div className="muted">No asset manifest recorded.</div>}
        </div>
      )}
    </div>
  );
}

function ComparisonView({ comparison }: { comparison: VideoComparison }) {
  const vc = comparison.version_comparison;
  const ec = comparison.evaluation_comparison;
  return (
    <div className="stack">
      <div className="grid grid-2">
        <div>
          <div className="field-label" style={{ marginBottom: 6 }}>Base · v{comparison.base.version}</div>
          <VideoPlayer src={comparison.base.stream_url} compact />
        </div>
        <div>
          <div className="field-label" style={{ marginBottom: 6 }}>Candidate · v{comparison.candidate.version}</div>
          <VideoPlayer src={comparison.candidate.stream_url} compact />
        </div>
      </div>

      {ec && (
        <div className="grid grid-3">
          {Object.entries(ec.score_deltas || {}).map(([key, val]: [string, any]) => (
            <div className="list-item" key={key}>
              <div className="field-label">{humanize(key)}</div>
              <div className="row" style={{ marginTop: 4 }}>
                <span className="mono">{val.base ?? 'N/A'}</span>
                <span>→</span>
                <span className="mono">{val.candidate ?? 'N/A'}</span>
                {val.delta !== null && (
                  <span className={`badge ${val.delta > 0 ? 'badge-success' : val.delta < 0 ? 'badge-danger' : 'badge-neutral'}`}>
                    {val.delta > 0 ? '+' : ''}{val.delta}
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {vc ? (
        <div className="grid grid-2">
          <div className="list-item">
            <div className="field-label">Verification verdict (VersionEvaluator)</div>
            <div className="row" style={{ marginTop: 6 }}>
              <StatusBadge status={vc.accepted ? 'approved' : 'blocked'} label={vc.accepted ? 'Accepted as best version (human approval still required)' : 'Not accepted'} />
              {vc.requires_human_review && <StatusBadge status="human_review_required" />}
            </div>
            <div className="secondary" style={{ fontSize: 12, marginTop: 6 }}>{vc.stop_reason}</div>
          </div>
          <div className="list-item">
            <div className="field-label">Regression & factual checks</div>
            <div className="kv-grid" style={{ marginTop: 6 }}>
              <span className="kv-key">Factual preserved</span><span className="kv-val">{String(vc.factual_integrity_preserved)}</span>
              <span className="kv-key">Improvements</span><span className="kv-val">{(vc.improvements || []).length}</span>
              <span className="kv-key">Regressions</span><span className="kv-val">{(vc.regressions || []).length}</span>
            </div>
          </div>
          {(vc.improvements || []).length > 0 && (
            <div className="list-item">
              <div className="field-label">Improvements / resolved</div>
              <ul>{vc.improvements.map((i: string) => <li key={i} className="secondary" style={{ fontSize: 12 }}>{i}</li>)}</ul>
            </div>
          )}
          {(vc.regressions || []).length > 0 && (
            <div className="list-item">
              <div className="field-label">Regressions / new weaknesses</div>
              <ul>{vc.regressions.map((i: string) => <li key={i} className="secondary" style={{ fontSize: 12 }}>{i}</li>)}</ul>
            </div>
          )}
        </div>
      ) : (
        <div className="alert alert-info">
          No persisted VersionEvaluator comparison found for these two versions; showing script and evaluation track deltas only. Numerical score increases alone never prove improvement without verification.
        </div>
      )}

      <div className="table-wrap">
        <table className="table">
          <thead><tr><th>Scene</th><th>Changed</th><th>Base narration</th><th>Candidate narration</th></tr></thead>
          <tbody>
            {comparison.beat_differences.map((b: any) => (
              <tr key={b.scene_index}>
                <td>{b.scene_index + 1}</td>
                <td>
                  {b.narration_changed && <span className="badge badge-warning">Narration</span>}
                  {b.caption_changed && <span className="badge badge-info">Caption</span>}
                  {b.visual_prompt_changed && <span className="badge badge-accent">Prompt</span>}
                  {!b.narration_changed && !b.caption_changed && !b.visual_prompt_changed && <span className="muted">Unchanged</span>}
                </td>
                <td>{b.base_narration}</td>
                <td>{b.candidate_narration}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
