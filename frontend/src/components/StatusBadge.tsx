import type { ImplementationStatus } from '../types';
import { humanize } from '../utils/format';

type Tone = 'success' | 'warning' | 'danger' | 'info' | 'accent' | 'neutral';

const STATUS_TONES: Record<string, Tone> = {
  operational: 'success',
  completed: 'success',
  evaluated: 'success',
  approved: 'success',
  evaluation_passed: 'success',
  idle: 'neutral',
  running: 'info',
  queued: 'info',
  created: 'info',
  connecting: 'info',
  pending: 'warning',
  waiting_for_approval: 'warning',
  pending_human_approval: 'warning',
  draft: 'warning',
  draft_needs_review: 'warning',
  pending_evaluation: 'warning',
  improvement_required: 'warning',
  needs_more_evidence: 'warning',
  needs_revision: 'warning',
  human_review_required: 'warning',
  partial: 'warning',
  revision_requested: 'warning',
  cancelling: 'warning',
  insufficient_evidence: 'warning',
  not_evaluated: 'neutral',
  unavailable: 'neutral',
  disabled: 'neutral',
  cancelled: 'neutral',
  blocked: 'danger',
  blocked_by_quality_gate: 'danger',
  failed: 'danger',
  evaluation_failed: 'danger',
  evaluation_error: 'danger',
  rejected: 'danger',
  error: 'danger',
};

export function StatusBadge({
  status,
  label,
  pulse = false,
}: {
  status: string | null | undefined;
  label?: string;
  pulse?: boolean;
}) {
  const key = (status || 'unavailable').toLowerCase();
  const tone = STATUS_TONES[key] || 'neutral';
  return (
    <span className={`badge badge-${tone}`} data-status={key}>
      <span
        className="badge-dot"
        style={pulse ? { animation: 'pulse 1.4s ease-in-out infinite' } : undefined}
      />
      {label || humanize(key)}
    </span>
  );
}

export function ImplementationBadge({ status }: { status: ImplementationStatus }) {
  const label =
    status === 'operational' ? 'Operational' : status === 'partial' ? 'Partial' : 'Unavailable';
  return <StatusBadge status={status} label={label} />;
}

export function ScoreBadge({ score, max = 10 }: { score: number | null | undefined; max?: number }) {
  if (score === null || score === undefined || !Number.isFinite(score)) {
    return <span className="badge badge-neutral">N/A</span>;
  }
  const ratio = score / max;
  const tone: Tone = ratio >= 0.7 ? 'success' : ratio >= 0.5 ? 'warning' : 'danger';
  return <span className={`badge badge-${tone}`}>{score.toFixed(2)}</span>;
}
