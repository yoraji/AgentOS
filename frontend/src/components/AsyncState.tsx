import type { ReactNode } from 'react';
import type { ApiError } from '../api/client';
import type { CapabilityStatus } from '../types';

export function LoadingState({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="state-box" role="status" aria-live="polite">
      <div className="spinner" />
      <div className="secondary">{label}</div>
    </div>
  );
}

export function EmptyState({
  title = 'No records found',
  message,
  action,
}: {
  title?: string;
  message?: string;
  action?: ReactNode;
}) {
  return (
    <div className="state-box">
      <div className="state-title">{title}</div>
      {message && <div className="state-message">{message}</div>}
      {action}
    </div>
  );
}

export function ErrorState({
  error,
  onRetry,
}: {
  error: ApiError | Error | null | undefined;
  onRetry?: () => void;
}) {
  if (!error) return null;
  const apiErr = 'code' in error ? (error as ApiError) : null;
  return (
    <div className="state-box" role="alert">
      <div className="state-title">Unable to load data</div>
      <div className="state-message">{error.message}</div>
      {apiErr?.requestId && <div className="mono muted">Request ID: {apiErr.requestId}</div>}
      {onRetry && (
        <button className="btn" onClick={onRetry} style={{ marginTop: 8 }}>
          Retry
        </button>
      )}
    </div>
  );
}

export function UnavailableState({ capability }: { capability: CapabilityStatus }) {
  return (
    <div className="card">
      <div className="row-between" style={{ marginBottom: 12 }}>
        <h2 className="card-title" style={{ fontSize: 16 }}>
          {capability.name}
        </h2>
        <span className="badge badge-neutral">Unavailable</span>
      </div>
      <p className="secondary" style={{ marginTop: 0 }}>
        {capability.summary}
      </p>
      {capability.missing_components.length > 0 && (
        <>
          <div className="field-label" style={{ marginBottom: 6 }}>
            Missing backend components (verified on disk)
          </div>
          <ul className="list-clean">
            {capability.missing_components.map((item) => (
              <li key={item} className="list-item secondary">
                {item}
              </li>
            ))}
          </ul>
        </>
      )}
      {capability.verified_notes.length > 0 && (
        <div className="muted" style={{ marginTop: 12, fontSize: 12 }}>
          {capability.verified_notes.join(' · ')}
        </div>
      )}
    </div>
  );
}
