import type { ScoutPick, ScoutTrendSignal } from '../types';

export function signalLabel(signal: ScoutTrendSignal | null | undefined): string | null {
  if (!signal) return null;
  if (signal.source === 'wikipedia_pageviews' && signal.metric.startsWith('growth_pct')) {
    return `Wikipedia reading +${Math.round(signal.value)}% this week`;
  }
  return `${signal.source}: ${signal.metric} ${signal.value}`;
}

export function evidenceLabel(depth: number | null | undefined): string {
  return depth === null || depth === undefined ? 'evidence: unknown' : `${depth.toLocaleString()} cited works`;
}

/** The facts line under a pick: the real signal and the evidence count, both from the Scout's tools. */
export function pickFacts(pick: ScoutPick): string {
  return [signalLabel(pick.trend_signal), evidenceLabel(pick.evidence_depth)].filter(Boolean).join(' · ');
}

/** A proposed reel angle. Choosing it never starts a run: `onChoose` only hands the angle to the person. */
export function ScoutPickCard({
  pick,
  rank,
  chooseLabel,
  onChoose,
}: {
  pick: ScoutPick;
  rank?: number;
  chooseLabel?: string;
  onChoose?: (pick: ScoutPick) => void;
}) {
  return (
    <article className="card stack" style={{ gap: 6 }} aria-label={`Proposal ${pick.proposal_id}: ${pick.angle}`}>
      <div className="row-between" style={{ alignItems: 'flex-start', gap: 12 }}>
        <div className="stack" style={{ gap: 4 }}>
          <h3 className="card-title" style={{ margin: 0 }}>
            {rank !== undefined && <span className="muted mono" style={{ marginRight: 8 }}>#{rank}</span>}
            {pick.angle}
          </h3>
          <span className="secondary">“{pick.hook}”</span>
        </div>
        {onChoose && (
          <button type="button" className="btn btn-primary btn-sm" onClick={() => onChoose(pick)}>
            {chooseLabel ?? 'Make this reel'}
          </button>
        )}
      </div>
      {pick.reason && <p className="small" style={{ margin: 0 }}>{pick.reason}</p>}
      <div className="small muted">{pickFacts(pick)}</div>
      {pick.evidence_examples.length > 0 && (
        <div className="small muted">
          Research on “{pick.research_query}”, e.g. {pick.evidence_examples[0]}
        </div>
      )}
      <div className="small muted">
        Based on: {pick.based_on}
        {pick.source_urls.slice(0, 3).map((url) => (
          <a key={url} href={url} target="_blank" rel="noreferrer noopener" style={{ marginLeft: 10 }}>
            source
          </a>
        ))}
      </div>
    </article>
  );
}
