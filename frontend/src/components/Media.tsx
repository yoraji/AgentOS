import { forwardRef, useImperativeHandle, useRef, useState } from 'react';
import { useAuthenticatedBlobUrl } from '../api/media';
import { formatSeconds } from '../utils/format';

export function AuthenticatedImage({
  src,
  alt,
  className = 'thumbnail',
}: {
  src: string | null | undefined;
  alt: string;
  className?: string;
}) {
  const { blobUrl, loading, error } = useAuthenticatedBlobUrl(src);
  if (!src) {
    return (
      <div className={className} style={{ display: 'grid', placeItems: 'center', color: 'var(--text-muted)', fontSize: 12 }}>
        No preview
      </div>
    );
  }
  if (loading) {
    return (
      <div className={className} style={{ display: 'grid', placeItems: 'center' }}>
        <div className="spinner" />
      </div>
    );
  }
  if (error || !blobUrl) {
    return (
      <div className={className} style={{ display: 'grid', placeItems: 'center', color: 'var(--danger)', fontSize: 12, padding: 8 }}>
        {error || 'Preview unavailable'}
      </div>
    );
  }
  return <img src={blobUrl} alt={alt} className={className} loading="lazy" />;
}

export interface VideoPlayerHandle {
  seekTo: (seconds: number) => void;
}

export const VideoPlayer = forwardRef<VideoPlayerHandle, {
  src: string | null | undefined;
  downloadName?: string;
  compact?: boolean;
}>(({ src, downloadName, compact = false }, ref) => {
  const { blobUrl, loading, error } = useAuthenticatedBlobUrl(src);
  const videoRef = useRef<HTMLVideoElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [videoError, setVideoError] = useState<string | null>(null);

  useImperativeHandle(ref, () => ({
    seekTo(seconds: number) {
      const el = videoRef.current;
      if (!el) return;
      el.currentTime = Math.max(0, seconds);
      setCurrentTime(el.currentTime);
      el.scrollIntoView?.({ behavior: 'smooth', block: 'nearest' });
    },
  }));

  if (!src) {
    return <div className="alert alert-info">No rendered video file is available for this version.</div>;
  }
  if (loading) {
    return (
      <div className="video-shell" style={{ minHeight: 240, display: 'grid', placeItems: 'center' }}>
        <div className="spinner" />
      </div>
    );
  }
  if (error || !blobUrl) {
    return <div className="alert alert-danger">{error || 'Unable to load video stream.'}</div>;
  }

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) void el.play();
    else el.pause();
  };

  return (
    <div className="video-shell" ref={containerRef}>
      <video
        ref={videoRef}
        src={blobUrl}
        playsInline
        preload="metadata"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => {
          setDuration(e.currentTarget.duration || 0);
          setVideoError(null);
        }}
        onError={() => setVideoError('The browser could not decode this video file (it may be incomplete or corrupted).')}
        onClick={togglePlay}
        style={compact ? { maxHeight: 300 } : undefined}
      />
      {videoError && <div className="alert alert-danger" style={{ margin: 8 }}>{videoError}</div>}
      <div className="video-controls">
        <button className="btn btn-sm" onClick={togglePlay} aria-label={playing ? 'Pause video' : 'Play video'}>
          {playing ? 'Pause' : 'Play'}
        </button>
        <span className="mono">{formatSeconds(currentTime)}</span>
        <input
          type="range"
          min={0}
          max={duration || 0}
          step={0.05}
          value={Math.min(currentTime, duration || 0)}
          aria-label="Seek video"
          onChange={(e) => {
            const t = Number(e.target.value);
            if (videoRef.current) videoRef.current.currentTime = t;
            setCurrentTime(t);
          }}
        />
        <span className="mono">{formatSeconds(duration)}</span>
        <button
          className="btn btn-sm btn-ghost"
          onClick={() => {
            if (document.fullscreenElement) void document.exitFullscreen();
            else void containerRef.current?.requestFullscreen?.();
          }}
          aria-label="Toggle fullscreen"
        >
          Fullscreen
        </button>
        <a className="btn btn-sm btn-ghost" href={blobUrl} download={downloadName || 'agentos-video.mp4'}>
          Download
        </a>
      </div>
    </div>
  );
});

VideoPlayer.displayName = 'VideoPlayer';
