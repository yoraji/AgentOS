import { useEffect, useState } from 'react';
import { api, ApiError } from '../api/client';
import type { Page, ScoutPick, ScoutRunDetail, ScoutRunSummary } from '../types';
import { formatRelative } from '../utils/format';
import { pickFacts } from './ScoutPickCard';

/**
 * Inside the New Run dialog: the picks of the latest finished Content Scout run, to fill in the topic. Scouting itself
 * runs on the Content Scout page (it takes minutes and streams its progress). Picking only fills in the topic: the
 * person still reviews it and starts the run.
 */
export function ScoutPanel({
  onPick,
  onOpenScout,
  disabled = false,
}: {
  onPick: (pick: ScoutPick) => void;
  onOpenScout: () => void;
  disabled?: boolean;
}) {
  const [latest, setLatest] = useState<ScoutRunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const page = await api.get<Page<ScoutRunSummary>>('/api/v1/scouts?page=1&page_size=10');
        const done = page.items.find((r) => r.status === 'completed' && (r.pick_count ?? 0) > 0);
        const detail = done ? await api.get<ScoutRunDetail>(`/api/v1/scouts/${encodeURIComponent(done.run_id)}`) : null;
        if (alive) setLatest(detail);
      } catch (err) {
        if (alive) setError(err instanceof ApiError ? err.message : 'Could not load scout picks');
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  const picks = latest?.result?.picks ?? [];

  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row-between">
        <span className="muted small">
          {loading
            ? 'Loading Content Scout picks…'
            : picks.length
              ? `Content Scout picks from ${formatRelative(latest?.completed_at ?? latest?.created_at)}. Choose one to fill in the topic.`
              : 'No Content Scout picks yet.'}
        </span>
        <button type="button" className="btn btn-sm" onClick={onOpenScout} disabled={disabled}>
          {picks.length ? 'Open Content Scout' : 'Scout topics'}
        </button>
      </div>
      {error && <div className="alert alert-danger">{error}</div>}
      {picks.length > 0 && (
        <ul className="pick-list" aria-label="Scout proposals" style={{ maxHeight: '32vh' }}>
          {picks.map((pick) => (
            <li key={pick.proposal_id}>
              <button
                type="button"
                className={`pick${chosen === pick.proposal_id ? ' active' : ''}`}
                aria-pressed={chosen === pick.proposal_id}
                disabled={disabled}
                onClick={() => {
                  setChosen(pick.proposal_id);
                  onPick(pick);
                }}
              >
                <span className="pick-title">{pick.angle}</span>
                <span className="pick-meta">“{pick.hook}”</span>
                <span className="pick-meta muted">{pickFacts(pick)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
