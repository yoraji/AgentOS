import { api } from '../api/client';
import { ErrorState, LoadingState, UnavailableState } from '../components';
import { useResource } from '../hooks/useResource';
import type { CapabilityStatus } from '../types';

export function AuditorPage() {
  const { data, loading, error, refetch } = useResource<CapabilityStatus>(() => api.get('/api/v1/auditor'), []);
  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Independent AI Auditor</h1>
          <p className="page-description">
            Planned second-pass evaluator to challenge primary findings and surface missed weaknesses without treating AI disagreement as automatic truth.
          </p>
        </div>
      </div>
      {loading && !data ? <LoadingState /> : error && !data ? <ErrorState error={error} onRetry={refetch} /> : data ? (
        <>
          <UnavailableState capability={data} />
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 8 }}>Intended design (once implemented)</h2>
            <p className="secondary" style={{ fontSize: 13 }}>
              The Control Center will compare the primary evaluator report against an independent auditor report, displaying shared findings,
              conflicting findings, unique findings, confidence and evidence, aggregation decisions, and mandatory human review for major disagreements.
              Contracts (<span className="mono">EvaluatorConfig</span>, <span className="mono">EvaluationDisagreement</span>) are already defined in
              <span className="mono"> app/agent/creative/contracts.py</span>, but no runtime exists today.
            </p>
          </div>
        </>
      ) : null}
    </div>
  );
}

export function MemoryPage() {
  const { data, loading, error, refetch } = useResource<CapabilityStatus>(() => api.get('/api/v1/memory'), []);
  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Creative Memory & Learning</h1>
          <p className="page-description">
            Planned persistent memory separating internal AI critiques, human-confirmed lessons, and validated real-audience learning.
          </p>
        </div>
      </div>
      {loading && !data ? <LoadingState /> : error && !data ? <ErrorState error={error} onRetry={refetch} /> : data ? (
        <>
          <UnavailableState capability={data} />
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 8 }}>Intended evidence tiers (once implemented)</h2>
            <div className="grid grid-3">
              <div className="list-item"><strong>Internal evaluation</strong><div className="muted" style={{ fontSize: 12 }}>AI critic hypotheses only; cannot become established lessons alone.</div></div>
              <div className="list-item"><strong>Human feedback</strong><div className="muted" style={{ fontSize: 12 }}>Human reviews, corrections, and explicit lesson promotion.</div></div>
              <div className="list-item"><strong>Audience performance</strong><div className="muted" style={{ fontSize: 12 }}>Real PerformanceIntelligence records with minimum sample thresholds.</div></div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
