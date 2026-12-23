import { useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { bootstrapTokenFromHash, getToken, setToken, subscribeAuth } from './api/client';
import { AppShell } from './components';
import { AgentDetailPage } from './pages/AgentDetailPage';
import { AgentsPage } from './pages/AgentsPage';
import { ApprovalsPage } from './pages/ApprovalsPage';
import { AudiencePage } from './pages/AudiencePage';
import { CommandCenterPage } from './pages/CommandCenterPage';
import { EvaluationDetailPage } from './pages/EvaluationDetailPage';
import { EvaluationsPage } from './pages/EvaluationsPage';
import { ImprovementsPage } from './pages/ImprovementsPage';
import { AuditorPage, MemoryPage } from './pages/UnavailableModules';
import { ResearchDetailPage } from './pages/ResearchDetailPage';
import { ResearchPage } from './pages/ResearchPage';
import { RunDetailPage } from './pages/RunDetailPage';
import {
  ComparePage,
  InvestigationPage,
  InvestigationsPage,
  ResearchConsolePage,
  StudioSectionPage,
  StudioSettingsPage,
} from './pages/ResearchStudioPages';
import { RunsPage } from './pages/RunsPage';
import { ScoutPage } from './pages/ScoutPage';
import { StudioPage } from './pages/StudioPage';
import { SystemPage } from './pages/SystemPage';
import { VideoDetailPage } from './pages/VideoDetailPage';

bootstrapTokenFromHash();

export function AuthGate({ children }: { children: React.ReactNode }) {
  const [token, setTokenState] = useState<string | null>(() => getToken());
  const [input, setInput] = useState('');

  useEffect(() => subscribeAuth(() => setTokenState(getToken())), []);

  if (!token) {
    return (
      <div className="auth-screen">
        <div className="card auth-card">
          <div className="brand" style={{ padding: '0 0 16px', borderBottom: '1px solid var(--border)', marginBottom: 16 }}>
            <div className="brand-mark">AO</div>
            <div>
              <div className="brand-title">AgentOS Control Center</div>
              <div className="brand-subtitle">Local operational interface</div>
            </div>
          </div>
          <h1 style={{ fontSize: 17, margin: '0 0 8px' }}>Enter your access token</h1>
          <p className="secondary" style={{ fontSize: 13, marginTop: 0 }}>
            The Control Center is protected by a local bearer token. You can find it in the terminal where you launched AgentOS or in
            <span className="mono"> output/.control_center_token</span>.
          </p>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (input.trim().length >= 16) {
                setToken(input.trim());
              }
            }}
            className="stack"
            style={{ gap: 12 }}
          >
            <div className="field">
              <label className="field-label" htmlFor="token-input">Bearer token</label>
              <input
                id="token-input"
                className="input mono"
                type="password"
                autoComplete="off"
                placeholder="Paste token…"
                value={input}
                onChange={(e) => setInput(e.target.value)}
              />
            </div>
            <button className="btn btn-primary" type="submit" disabled={input.trim().length < 16}>
              Unlock Control Center
            </button>
          </form>
        </div>
      </div>
    );
  }

  return <>{children}</>;
}

export function AppRoutes() {
  return (
    <AuthGate>
      <AppShell>
        <Routes>
          <Route path="/" element={<CommandCenterPage />} />
          <Route path="/agents" element={<AgentsPage />} />
          <Route path="/agents/:agentId" element={<AgentDetailPage />} />
          <Route path="/runs" element={<RunsPage />} />
          <Route path="/runs/:runId" element={<RunDetailPage />} />
          <Route path="/scout" element={<ScoutPage />} />
          <Route path="/scout/:runId" element={<ScoutPage />} />
          <Route path="/studio" element={<StudioPage />} />
          <Route path="/studio/:videoId" element={<VideoDetailPage />} />
          <Route path="/evaluations" element={<EvaluationsPage />} />
          <Route path="/evaluations/:reportId" element={<EvaluationDetailPage />} />
          <Route path="/auditor" element={<AuditorPage />} />
          <Route path="/improvements" element={<ImprovementsPage />} />
          <Route path="/approvals" element={<ApprovalsPage />} />
          <Route path="/research-studio" element={<ResearchConsolePage />} />
          <Route path="/research-studio/evidence" element={<StudioSectionPage section="evidence" />} />
          <Route path="/research-studio/graph" element={<StudioSectionPage section="graph" />} />
          <Route path="/research-studio/evaluation" element={<StudioSectionPage section="evaluation" />} />
          <Route path="/research-studio/settings" element={<StudioSettingsPage />} />
          <Route path="/investigations" element={<InvestigationsPage />} />
          <Route path="/investigations/compare" element={<ComparePage />} />
          <Route path="/investigations/:runId" element={<InvestigationPage />} />
          <Route path="/research" element={<ResearchPage />} />
          <Route path="/research/:runId" element={<ResearchDetailPage />} />
          <Route path="/memory" element={<MemoryPage />} />
          <Route path="/audience" element={<AudiencePage />} />
          <Route path="/system" element={<SystemPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </AuthGate>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
