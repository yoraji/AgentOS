import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App, { AppRoutes, AuthGate } from '../App';
import { api, bootstrapTokenFromHash, clearToken, getToken, setToken, streamRunEvents } from '../api/client';
import { EmptyState, ErrorState } from '../components/AsyncState';
import { EventTimeline } from '../components/EventTimeline';
import { StatusBadge } from '../components/StatusBadge';
import { ApprovalSummary, EvaluationDetail, RunEvent, RunSummary, SystemOverview } from '../types';

const TOKEN = 'test-frontend-token-1234567890';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const baseRun: RunSummary = {
  run_id: '20261214-120000-pipeline-habit-test',
  topic: 'How long does it take to build a habit?',
  execution_type: 'pipeline',
  status: 'waiting_for_approval',
  created_at: '2026-12-14T12:00:00+00:00',
  started_at: '2026-12-14T12:00:01+00:00',
  completed_at: '2026-12-14T12:01:00+00:00',
  duration_ms: 59000,
  current_stage: 'waiting_for_approval',
  cancel_requested: false,
  error: null,
  has_video: true,
  video_id: '20261214-120000-pipeline-habit-test',
  publish_status: 'pending_human_approval',
  quality_approved: true,
  approval_status: 'pending',
  pending_approval_id: 'apr_habit_v1',
};

const baseHealth = {
  api_status: 'ok',
  database_status: 'ok',
  storage_status: 'ok',
  storage_free_bytes: 5_000_000_000,
  storage_total_bytes: 50_000_000_000,
  ffmpeg_available: true,
  fonts_available: true,
  background_tasks_active: 0,
  provider_keys_configured: { openai: false, elevenlabs: false, creative_vision: false, creative_asr: false },
  recent_error_count: 0,
  process: { rss_bytes: 100_000_000 },
  gpu_status: 'unavailable',
};

const baseOverview: SystemOverview = {
  health: baseHealth,
  agents: [
    {
      agent_id: 'research_agent',
      name: 'ResearchAgent',
      purpose: 'Scholarly research',
      responsibilities: [],
      implementation_status: 'operational',
      operational_state: 'idle',
      model_provider: 'offline_deterministic',
      model_identifier: 'deterministic_policy',
      tool_count: 7,
      dependencies: [],
      active_runs: 0,
      total_executions: 3,
      failed_executions: 0,
      last_execution_at: null,
      notes: [],
    },
    {
      agent_id: 'independent_auditor',
      name: 'Independent AI Auditor',
      purpose: 'Planned auditor',
      responsibilities: [],
      implementation_status: 'unavailable',
      operational_state: 'unavailable',
      model_provider: null,
      model_identifier: null,
      tool_count: 0,
      dependencies: [],
      active_runs: 0,
      total_executions: 0,
      failed_executions: 0,
      last_execution_at: null,
      notes: [],
    },
  ],
  run_stats: {
    total_runs: 4,
    successful_runs: 3,
    failed_runs: 1,
    cancelled_runs: 0,
    blocked_runs: 0,
    active_runs: 0,
    pending_approvals: 1,
    average_duration_ms: 45000,
    videos_produced: 2,
    evaluation_reports: 1,
    by_status: {},
  },
  recent_activity: [],
  priorities: {
    failed_runs: { total: 0, items: [] },
    pending_approvals: { total: 0, items: [] },
    blocked_evaluations: { total: 0, items: [] },
    recent_errors: { total: 0, items: [] },
  },
  capabilities: [],
};

function installFetchMock(handler?: (url: string, init?: RequestInit) => Response | undefined | Promise<Response | undefined>) {
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, init });
    const custom = await handler?.(url, init);
    if (custom) return custom;
    if (url.startsWith('/api/v1/system/health')) return jsonResponse(baseHealth);
    if (url.startsWith('/api/v1/system/overview')) return jsonResponse(baseOverview);
    if (url.startsWith('/api/v1/runs?status=waiting_for_approval')) return jsonResponse({ items: [baseRun], total: 1, page: 1, page_size: 1 });
    if (url.startsWith('/api/v1/runs/') && url.endsWith('/events?limit=2000')) return jsonResponse([]);
    if (url.startsWith('/api/v1/runs?')) return jsonResponse({ items: [baseRun], total: 1, page: 1, page_size: 20 });
    if (url === '/api/v1/agents') return jsonResponse(baseOverview.agents);
    if (url === '/api/v1/tools') return jsonResponse([]);
    if (url.startsWith('/api/v1/approvals?')) return jsonResponse({ items: [], total: 0, page: 1, page_size: 10 });
    return jsonResponse({ items: [], total: 0, page: 1, page_size: 20 });
  });
  vi.stubGlobal('fetch', fn);
  return { fn, calls };
}

beforeEach(() => {
  sessionStorage.clear();
  window.location.hash = '';
  window.history.replaceState(null, '', '/');
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Authentication & API client', () => {
  it('shows the unlock screen without a token and unlocks with a valid token', async () => {
    installFetchMock();
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AuthGate>
          <div>Protected content</div>
        </AuthGate>
      </MemoryRouter>,
    );
    expect(screen.getByText('Enter your access token')).toBeInTheDocument();
    expect(screen.queryByText('Protected content')).not.toBeInTheDocument();

    const button = screen.getByRole('button', { name: 'Unlock Control Center' });
    expect(button).toBeDisabled();
    await user.type(screen.getByLabelText('Bearer token'), TOKEN);
    expect(button).toBeEnabled();
    await user.click(button);
    expect(getToken()).toBe(TOKEN);
    expect(await screen.findByText('Protected content')).toBeInTheDocument();
  });

  it('extracts #token= from URL hash and strips it from browser history', () => {
    window.location.hash = `#token=${TOKEN}`;
    const token = bootstrapTokenFromHash();
    expect(token).toBe(TOKEN);
    expect(getToken()).toBe(TOKEN);
    expect(window.location.hash).toBe('');
  });

  it('attaches Authorization header and normalizes error envelopes', async () => {
    setToken(TOKEN);
    const { calls } = installFetchMock((url) => {
      if (url === '/api/v1/runs') {
        return jsonResponse({ error: { code: 'rate_limited', message: 'Too many requests', request_id: 'req_1' } }, 429);
      }
      return undefined;
    });
    await expect(api.get('/api/v1/runs')).rejects.toMatchObject({ status: 429, code: 'rate_limited' });
    const headers = new Headers(calls[0].init?.headers);
    expect(headers.get('Authorization')).toBe(`Bearer ${TOKEN}`);
  });

  it('clears the stored token on HTTP 401', async () => {
    setToken(TOKEN);
    installFetchMock(() => jsonResponse({ error: { code: 'unauthorized', message: 'Invalid token' } }, 401));
    await expect(api.get('/api/v1/system/overview')).rejects.toMatchObject({ status: 401 });
    expect(getToken()).toBeNull();
  });
});

describe('Navigation & shared states', () => {
  it('renders all 12 navigation modules and navigates between pages', async () => {
    setToken(TOKEN);
    installFetchMock();
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(await screen.findByRole('heading', { name: 'Command Center' })).toBeInTheDocument();
    const nav = screen.getByRole('complementary', { name: 'Primary navigation' });
    for (const label of [
      'Command Center', 'Agents', 'Runs', 'Creative Studio', 'Evaluation Center', 'Auditor',
      'Improvement Center', 'Approvals', 'Research & Evidence', 'Creative Memory',
      'Audience Intelligence', 'System Administration',
    ]) {
      expect(within(nav).getByText(label)).toBeInTheDocument();
    }
    expect(within(nav).getByText('1')).toBeInTheDocument(); // pending approvals badge
    expect(await screen.findByText('Total runs')).toBeInTheDocument();

    await user.click(within(nav).getByText('Agents'));
    expect(await screen.findByRole('heading', { name: 'Agent Observatory' })).toBeInTheDocument();
    expect(screen.getByText('ResearchAgent')).toBeInTheDocument();
    expect(screen.getAllByText('Unavailable').length).toBeGreaterThan(0);

    await user.click(within(nav).getByText('Runs'));
    expect(await screen.findByRole('heading', { name: 'Run Management' })).toBeInTheDocument();
    expect(await screen.findByText('How long does it take to build a habit?')).toBeInTheDocument();
  });

  it('renders empty and error states with retry callback', async () => {
    const onRetry = vi.fn();
    const { rerender } = render(<EmptyState title="Nothing here" message="Try again later" />);
    expect(screen.getByText('Nothing here')).toBeInTheDocument();
    rerender(<ErrorState error={Object.assign(new Error('Server exploded'), { code: 'internal_error' })} onRetry={onRetry} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Server exploded');
    await userEvent.setup().click(screen.getByRole('button', { name: 'Retry' }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it('shows an error state when Command Center API fails and recovers on retry', async () => {
    setToken(TOKEN);
    let fail = true;
    installFetchMock((url) => {
      if (url === '/api/v1/system/overview' && fail) {
        return jsonResponse({ error: { code: 'internal_error', message: 'Database locked' } }, 500);
      }
      return undefined;
    });
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText('Database locked')).toBeInTheDocument();
    fail = false;
    await userEvent.setup().click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByRole('heading', { name: 'Command Center' })).toBeInTheDocument();
  });
});

describe('Runs, filtering, and ReAct timeline', () => {
  it('filters runs by search text and status', async () => {
    setToken(TOKEN);
    const { calls } = installFetchMock((url) => {
      if (url.startsWith('/api/v1/runs?')) {
        const params = new URL(url, 'http://localhost').searchParams;
        if (params.get('status') === 'failed') {
          return jsonResponse({ items: [], total: 0, page: 1, page_size: 20 });
        }
        if (params.get('search') === 'procrastination') {
          return jsonResponse({
            items: [{ ...baseRun, run_id: 'run-procrastination', topic: 'Why do we procrastinate?' }],
            total: 1,
            page: 1,
            page_size: 20,
          });
        }
      }
      return undefined;
    });
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={['/runs']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText('How long does it take to build a habit?')).toBeInTheDocument();

    await user.type(screen.getByLabelText('Search runs'), 'procrastination');
    await waitFor(() => expect(screen.getByText('Why do we procrastinate?')).toBeInTheDocument());
    expect(calls.some((c) => decodeURIComponent(c.url).includes('search=procrastination'))).toBe(true);

    await user.selectOptions(screen.getByLabelText('Filter by status'), 'failed');
    await waitFor(() => expect(screen.getByText('No runs match your filters')).toBeInTheDocument());
    expect(calls.some((c) => c.url.includes('status=failed'))).toBe(true);
  });

  it('visualizes Decision -> Tool Execution -> Observation and expands redacted details', async () => {
    const user = userEvent.setup();
    const events: RunEvent[] = [
      {
        seq: 1, event_id: 'e1', run_id: 'r1', agent_id: 'research_agent',
        event_type: 'agent.decision_recorded', timestamp: '2026-12-14T12:00:00Z', status: 'running',
        severity: 'info', correlation_id: null, provenance: 'live',
        data: { iteration: 1, decision_summary: 'Search OpenAlex for habit studies', action: 'search_references', arguments: { query: 'habits', api_key: '[REDACTED]' } },
      },
      {
        seq: 2, event_id: 'e2', run_id: 'r1', agent_id: 'research_agent',
        event_type: 'tool.execution_completed', timestamp: '2026-12-14T12:00:02Z', status: 'completed',
        severity: 'info', correlation_id: null, provenance: 'live',
        data: { tool_name: 'search_references', latency_ms: 800, observation_summary: 'Found 4 peer-reviewed references', arguments: { query: 'habits', api_key: '[REDACTED]' } },
      },
    ];
    render(<EventTimeline events={events} />);
    expect(screen.getByText('Search OpenAlex for habit studies')).toBeInTheDocument();
    expect(screen.getByText('Found 4 peer-reviewed references')).toBeInTheDocument();
    expect(screen.getByText('Tool executed · search_references')).toBeInTheDocument();

    await user.click(screen.getByText('Found 4 peer-reviewed references'));
    expect(screen.getByText(/"api_key": "\[REDACTED\]"/)).toBeInTheDocument();
  });

  it('reconnects SSE streams with after_seq and deduplicates old events', async () => {
    setToken(TOKEN);
    const encoder = new TextEncoder();
    const requestedUrls: string[] = [];
    let callCount = 0;
    const makeStream = (frames: string[]) =>
      new Response(
        new ReadableStream({
          start(controller) {
            frames.forEach((f) => controller.enqueue(encoder.encode(f)));
            controller.close();
          },
        }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      );

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      requestedUrls.push(String(input));
      callCount += 1;
      if (callCount === 1) {
        return makeStream([
          ': heartbeat\n\n',
          `id: 1\nevent: run.started\ndata: ${JSON.stringify({ seq: 1, event_id: 'e1', run_id: 'r1', event_type: 'run.started', timestamp: '2026-12-14T12:00:00Z', status: 'running', severity: 'info', provenance: 'live', data: {} })}\n\n`,
        ]);
      }
      return makeStream([
        `id: 1\nevent: run.started\ndata: ${JSON.stringify({ seq: 1, event_id: 'e1', run_id: 'r1', event_type: 'run.started', timestamp: '2026-12-14T12:00:00Z', status: 'running', severity: 'info', provenance: 'live', data: {} })}\n\n`,
        `id: 2\nevent: run.completed\ndata: ${JSON.stringify({ seq: 2, event_id: 'e2', run_id: 'r1', event_type: 'run.completed', timestamp: '2026-12-14T12:00:05Z', status: 'completed', severity: 'info', provenance: 'live', data: {} })}\n\n`,
      ]);
    }));

    const received: number[] = [];
    const controller = new AbortController();
    await streamRunEvents('r1', {
      afterSeq: 0,
      signal: controller.signal,
      maxRetries: 2,
      onEvent: (ev) => {
        received.push(ev.seq);
        if (ev.seq === 2) controller.abort();
      },
    });

    expect(received).toEqual([1, 2]);
    expect(requestedUrls[0]).toContain('after_seq=0');
    expect(requestedUrls[1]).toContain('after_seq=1');
  });
});

describe('Evaluation Center & Approvals', () => {
  const evalDetail: EvaluationDetail = {
    report_id: 'eval_abc_v1',
    run_id: 'run-1',
    video_id: 'run-1',
    version: 1,
    created_at: '2026-12-14T12:00:00Z',
    decision_state: 'needs_more_evidence',
    publish_status: 'pending_human_approval',
    creative_score: 7.5,
    factual_score: 10,
    technical_score: 9,
    evaluated_dimensions: 8,
    total_dimensions: 12,
    critical_failures: 0,
    evaluator_model: 'deterministic-rubric',
    gate: {
      decision_state: 'needs_more_evidence',
      publish_status: 'pending_human_approval',
      requires_human_review: true,
      blocking_failure_ids: [],
      requested_observations: ['visual_semantics'],
      reasons: ['Semantic VLM evidence unavailable.'],
    },
    video_stream_url: '/api/v1/artifacts/run-1/final.mp4',
    report: {
      report_id: 'eval_abc_v1',
      schema_version: '3.1.0',
      rubric_version: '3.1.0',
      profile_id: 'psychology_discipline',
      duration_seconds: 30,
      evaluator: { evaluator_id: 'primary', model_name: 'deterministic-rubric' },
      observations: [],
      critical_failures: [],
      track_scores: {
        creative_quality: 7.5,
        factual_integrity: 10,
        technical_correctness: 9,
        predicted_audience_potential: 6.4,
        observed_audience_performance: null,
      },
      missing_evidence: ['visual_semantics'],
      capabilities_unavailable: ['vlm_unavailable'],
      created_at: '2026-12-14T12:00:00Z',
      findings: [
        'hook_strength', 'storytelling', 'narrative_coherence', 'emotional_engagement',
        'visual_relevance', 'visual_variety', 'pacing', 'narration_quality',
        'audio_quality', 'caption_quality', 'ending_effectiveness', 'factual_reliability',
      ].map((dim, idx) => ({
        finding_id: `find_${dim}`,
        dimension: dim,
        state: dim === 'visual_relevance' || dim === 'emotional_engagement' ? 'insufficient_evidence' : 'evaluated',
        score: dim === 'visual_relevance' || dim === 'emotional_engagement' ? null : 8.0,
        abstained: dim === 'visual_relevance' || dim === 'emotional_engagement',
        abstention_reason: dim === 'visual_relevance' || dim === 'emotional_engagement' ? 'Vision model unavailable.' : null,
        explanation: `Evaluation of ${dim}`,
        observation_ids: [],
        confidence: 0.8,
        source: 'model_interpretation',
        limitations: [],
        weaknesses: idx === 6 ? [{
          weakness_id: 'w_pacing_01',
          dimension: 'pacing',
          description: 'Scene 2 has a 5.0s frozen tail.',
          severity: 'major',
          observation_ids: ['obs_1'],
          start_seconds: 12.5,
          end_seconds: 17.5,
          scene_index: 1,
          owner_component: 'renderer',
          source: 'deterministic_measurement',
          recommended_correction: 'Use continuous camera drift.',
        }] : [],
        recommended_corrections: [],
      })),
    },
  };

  it('renders all 12 dimensions, shows N/A for abstained semantic dimensions, and seeks to weakness timestamps', async () => {
    setToken(TOKEN);
    installFetchMock((url) => {
      if (url === '/api/v1/evaluations/eval_abc_v1') return jsonResponse(evalDetail);
      if (url === '/api/v1/artifacts/run-1/final.mp4') {
        return new Response(new Blob([new Uint8Array([0, 1, 2])], { type: 'video/mp4' }));
      }
      return undefined;
    });
    render(
      <MemoryRouter initialEntries={['/evaluations/eval_abc_v1']}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(await screen.findByRole('heading', { name: 'Visual Relevance' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Factual Reliability' })).toBeInTheDocument();
    expect(screen.getAllByText('N/A (no score)')).toHaveLength(2);
    expect(screen.getAllByText('Insufficient Evidence').length).toBeGreaterThan(0);
    expect(screen.getByText('Scene 2 has a 5.0s frozen tail.')).toBeInTheDocument();

    const video = document.querySelector('video') as HTMLVideoElement;
    expect(video).not.toBeNull();
    const seekBtn = screen.getByRole('button', { name: /12\.50s/ });
    await userEvent.setup().click(seekBtn);
    expect(video.currentTime).toBe(12.5);
  });

  it('requires explicit confirmation before submitting an approval decision', async () => {
    setToken(TOKEN);
    const approval: ApprovalSummary = {
      approval_id: 'apr_1',
      run_id: 'run-1',
      video_id: 'run-1',
      version: 1,
      status: 'pending',
      reason: 'Rendered video awaits human review.',
      proposed_action: 'review_video_for_manual_tiktok_publish',
      requested_at: '2026-12-14T12:00:00Z',
      decided_at: null,
      actor_id: null,
      decision: null,
      explanation: null,
      topic: 'Habit formation',
      has_video: false,
      decision_state: 'improvement_required',
      creative_score: 7.2,
      factual_score: 10,
      technical_score: 8.0,
      critical_failures: [],
      warnings: [],
    };
    const posts: Array<{ url: string; body: any }> = [];
    installFetchMock(async (url, init) => {
      if (url.startsWith('/api/v1/approvals?') && new URL(url, 'http://localhost').searchParams.get('status') === 'pending') {
        return jsonResponse({ items: [approval], total: 1, page: 1, page_size: 10 });
      }
      if (url === '/api/v1/approvals/apr_1/decision' && init?.method === 'POST') {
        posts.push({ url, body: JSON.parse(String(init.body)) });
        return jsonResponse({ ...approval, status: 'approved', decision: 'approve', decided_at: '2026-12-14T12:05:00Z', actor_id: 'owner' });
      }
      return undefined;
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={['/approvals']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText('Habit formation')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Approve for manual publish' }));

    const dialog = screen.getByRole('dialog');
    const confirmBtn = within(dialog).getByRole('button', { name: 'Approve' });
    expect(confirmBtn).toBeDisabled();
    await user.type(within(dialog).getByLabelText(/Explanation/), 'Verified visuals and claims.');
    await user.click(within(dialog).getByRole('checkbox'));
    expect(confirmBtn).toBeEnabled();
    await user.click(confirmBtn);

    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0].body).toMatchObject({ decision: 'approve', confirm: true, actor_id: 'owner', explanation: 'Verified visuals and claims.' });
  });

  it('marks unimplemented Auditor and Creative Memory modules as unavailable', async () => {
    setToken(TOKEN);
    const cap = {
      availability: 'unavailable',
      capability_id: 'creative_memory',
      name: 'Creative Memory & Learning',
      status: 'unavailable',
      summary: 'Only CreativeLesson / EvidenceTier models exist; no persistent memory store.',
      missing_components: ['CreativeMemory persistence store'],
      verified_notes: [],
    };
    installFetchMock((url) => {
      if (url === '/api/v1/memory') return jsonResponse(cap);
      if (url === '/api/v1/auditor') return jsonResponse({ ...cap, capability_id: 'independent_auditor', name: 'Independent AI Auditor' });
      return undefined;
    });
    const { unmount } = render(
      <MemoryRouter initialEntries={['/memory']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText('Missing backend components (verified on disk)')).toBeInTheDocument();
    expect(screen.getByText('CreativeMemory persistence store')).toBeInTheDocument();
    unmount();

    render(
      <MemoryRouter initialEntries={['/auditor']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByRole('heading', { name: 'Independent AI Auditor' })).toBeInTheDocument();
    expect(screen.getByText('Independent AI Auditor', { selector: 'h2' })).toBeInTheDocument();
  });
});
