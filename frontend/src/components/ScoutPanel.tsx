import { useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../api/client';
import type { ScoutPick, ScoutResult } from '../types';

function elapsedLabel(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return m ? `${m}m ${s.toString().padStart(2, '0')}s` : `${s}s`;
}

function signalLabel(pick: ScoutPick): string | null {
  const s = pick.trend_signal;
  if (!s) return null;
  if (s.source === 'wikipedia_pageviews' && s.metric.startsWith('growth_pct')) {
    return `Wikipedia reading +${Math.round(s.value)}% this week`;
  }
  return `${s.source}: ${s.metric} ${s.value}`;
}

/**
 * Asks the ContentScout for reel angles and lets the person pick one. Picking only fills in the topic:
 * the person still reviews it and starts the run.
 */
export function ScoutPanel({ onPick, disabled = false }: { onPick: (pick: ScoutPick) => void; disabled?: boolean }) {
  const [running, setRunning] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [result, setResult] = useState<ScoutResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    if (!running) return;
    const started = Date.now();
    const timer = window.setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [running]);

  const scout = async () => {
    setRunning(true);
    setElapsed(0);
    setError(null);
    setResult(null);
    setChosen(null);
    try {
      const res = await api.post<ScoutResult>('/api/v1/topics/scout');
      if (mounted.current) setResult(res);
    } catch (err) {
      if (mounted.current) setError(err instanceof ApiError ? err.message : 'The Scout failed');
    } finally {
      if (mounted.current) setRunning(false);
    }
  };

  const choose = (pick: ScoutPick) => {
    setChosen(pick.proposal_id);
    onPick(pick);
  };

  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row-between">
        <span className="muted small">Let the Scout find the best next AI/tech reels. You choose; nothing starts by itself.</span>
        <button type="button" className="btn btn-sm" onClick={scout} disabled={running || disabled}>
          {running ? `Scouting… ${elapsedLabel(elapsed)}` : result ? 'Scout again' : 'Scout topics'}
        </button>
      </div>
      {running && (
        <div className="alert alert-info" role="status">
          Gathering signals, checking evidence and wording angles. This usually takes 1–3 minutes.
        </div>
      )}
      {error && <div className="alert alert-danger">{error}</div>}
      {result && result.picks.length > 0 && (
        <ul className="pick-list" aria-label="Scout proposals" style={{ maxHeight: '40vh' }}>
          {result.picks.map((pick) => {
            const signal = signalLabel(pick);
            return (
              <li key={pick.proposal_id}>
                <button
                  type="button"
                  className={`pick${chosen === pick.proposal_id ? ' active' : ''}`}
                  aria-pressed={chosen === pick.proposal_id}
                  onClick={() => choose(pick)}
                >
                  <span className="pick-title">{pick.angle}</span>
                  <span className="pick-meta">“{pick.hook}”</span>
                  {pick.reason && <span className="pick-meta muted">{pick.reason}</span>}
                  <span className="pick-meta muted">
                    {[
                      signal,
                      pick.evidence_depth !== null ? `${pick.evidence_depth.toLocaleString()} cited works` : 'evidence: unknown',
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </span>
                  {pick.evidence_examples.length > 0 && (
                    <span className="pick-meta muted">
                      Research on “{pick.research_query}”, e.g. {pick.evidence_examples[0]}
                    </span>
                  )}
                </button>
                {pick.source_urls.length > 0 && (
                  <span className="pick-meta muted" style={{ paddingLeft: 10 }}>
                    {pick.source_urls.slice(0, 2).map((url) => (
                      <a key={url} href={url} target="_blank" rel="noreferrer noopener" style={{ marginRight: 10 }}>
                        source
                      </a>
                    ))}
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      )}
      {result && result.notes.map((note) => (
        <div key={note} className="alert alert-warning">{note}</div>
      ))}
    </div>
  );
}
