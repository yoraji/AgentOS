import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import { EmptyState, ErrorState, LoadingState, Pagination, StatusBadge } from '../components';
import { AuthenticatedImage } from '../components/Media';
import { useResource } from '../hooks/useResource';
import type { Page, VideoSummary } from '../types';
import { formatSeconds, formatTimestamp } from '../utils/format';

export function StudioPage() {
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const query = new URLSearchParams({ page: String(page), page_size: '18', ...(search ? { search } : {}) }).toString();
  const { data, loading, error, refetch } = useResource<Page<VideoSummary>>(
    () => api.get(`/api/v1/videos?${query}`),
    [query],
  );

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Creative Studio</h1>
          <p className="page-description">
            Inspect rendered vertical videos, scene compositions, narration, captions, and immutable revision versions.
          </p>
        </div>
      </div>

      <div className="toolbar">
        <input
          className="input search-input"
          type="search"
          placeholder="Search videos by title, topic, or run ID…"
          aria-label="Search videos"
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            setPage(1);
          }}
        />
      </div>

      {loading && !data ? (
        <LoadingState label="Loading video library…" />
      ) : error && !data ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No videos rendered yet"
          message="Videos appear here after a pipeline run passes the pre-production quality gate and renders an MP4."
          action={<Link className="btn btn-primary" to="/runs">Go to Runs</Link>}
        />
      ) : (
        <>
          <div className="grid grid-3">
            {data.items.map((video) => (
              <Link key={video.video_id} to={`/studio/${encodeURIComponent(video.video_id)}`} className="card" style={{ padding: 12 }}>
                <div style={{ position: 'relative', maxWidth: 210, margin: '0 auto 10px' }}>
                  <AuthenticatedImage src={video.thumbnail_url || video.poster_url} alt={video.title} />
                  {video.version > 1 && (
                    <span className="badge badge-accent" style={{ position: 'absolute', top: 8, left: 8 }}>
                      v{video.version}
                    </span>
                  )}
                </div>
                <div className="table-primary" style={{ fontSize: 13.5 }}>{video.title}</div>
                <div className="muted" style={{ fontSize: 11.5, margin: '2px 0 8px' }}>{video.topic}</div>
                <div className="row" style={{ gap: 6, marginBottom: 6 }}>
                  <StatusBadge status={video.evaluation_status} />
                  <StatusBadge status={video.approval_status} />
                </div>
                <div className="row-between muted" style={{ fontSize: 11 }}>
                  <span>{formatSeconds(video.duration_seconds)} · v{video.version}</span>
                  <span title={video.created_at}>{formatTimestamp(video.created_at)}</span>
                </div>
              </Link>
            ))}
          </div>
          <Pagination page={data.page} pageSize={data.page_size} total={data.total} onPageChange={setPage} />
        </>
      )}
    </div>
  );
}
