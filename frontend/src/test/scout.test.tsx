import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { clearToken, setToken } from '../api/client';
import { NewRunModal } from '../components/NewRunModal';
import { ScoutPage, scoutActivity } from '../pages/ScoutPage';
import type { RunEvent, ScoutPick, ScoutRunDetail, ScoutRunSummary } from '../types';

const PICK_1: ScoutPick = {
  proposal_id: 'P1',
  angle: 'How to spot text written by AI',
  hook: 'This is how you spot AI writing',
  reason: 'Wikipedia reading of Signs of AI writing rose 317% in a week',
  pillar: 'ai_technology_future',
  based_on: 'Signs of AI writing',
  source_kind: 'trend_signal',
  source_urls: ['https://en.wikipedia.org/wiki/Signs_of_AI_writing'],
  trend_signal: {
    keyword: 'Signs of AI writing',
    source: 'wikipedia_pageviews',
    metric: 'growth_pct_7d',
    value: 317,
    captured_at: '2026-12-23T00:00:00+00:00',
    url: 'https://en.wikipedia.org/wiki/Signs_of_AI_writing',
  },
  research_query: 'AI text detection',
  evidence_depth: 1200,
  evidence_examples: ['Do teachers spot AI? (2024, cited 327)'],
};

const PICK_2: ScoutPick = {
  proposal_id: 'P2',
  angle: 'Why AI chatbots flatter you',
  hook: 'Your chatbot agrees with you too much',
  reason: '',
  pillar: 'ai_technology_future',
  based_on: 'SycEval: Evaluating LLM Sycophancy',
  source_kind: 'scholarly_openalex',
  source_urls: ['https://doi.org/10.1/syc'],
  trend_signal: null,
  research_query: 'LLM sycophancy',
  evidence_depth: null,
  evidence_examples: [],
};

const DONE: ScoutRunSummary = {
  run_id: '20261223-101500-scout',
  status: 'completed',
  created_at: '2026-12-23T10:15:00+00:00',
  completed_at: '2026-12-23T10:17:10+00:00',
  duration_ms: 130000,
  current_stage: 'finishing',
  cancel_requested: false,
  error: null,
  pick_count: 2,
  candidates_seen: 2,
  decision_mode: 'llm',
};

const DONE_DETAIL: ScoutRunDetail = {
  ...DONE,
  result: {
    picks: [PICK_1, PICK_2],
    candidates: [
      { candidate_id: 'T1', topic: 'Signs of AI writing', source_kind: 'trend_signal', source_urls: [PICK_1.source_urls[0]],
        trend_signal: PICK_1.trend_signal, research_query: 'Signs of AI writing', evidence_depth: 86 },
      { candidate_id: 'T2', topic: 'SycEval: Evaluating LLM Sycophancy', source_kind: 'scholarly_openalex',
        source_urls: ['https://doi.org/10.1/syc'], trend_signal: null, research_query: null, evidence_depth: null },
    ],
    status: 'awaiting_human_choice',
    stop_reason: 'final_answer',
    iterations: 7,
    decision_mode: 'llm',
    candidates_seen: 2,
    notes: [],
  },
};

function ev(seq: number, event_type: string, data: Record<string, unknown> = {}, runId = DONE.run_id): RunEvent {
  return {
    seq, event_id: `e${seq}`, run_id: runId, agent_id: 'content_scout', event_type, timestamp: '2026-12-23T10:15:0' + (seq % 10) + '+00:00',
    status: 'info', severity: 'info', correlation_id: null, provenance: 'live', data,
  };
}

const DONE_EVENTS: RunEvent[] = [
  ev(1, 'run.created'),
  ev(2, 'run.started'),
  ev(3, 'tool.execution_started', { tool_name: 'search_fresh_research', arguments: { query: 'LLM sycophancy', source: 'openalex' } }),
  ev(4, 'tool.execution_completed', { tool_name: 'search_fresh_research', observation_summary: 'T2 | SycEval: Evaluating LLM Sycophancy | source: scholarly_openalex\n   note: …' }),
  ev(5, 'tool.execution_failed', { tool_name: 'propose_angle', error: "Tool 'propose_angle' failed: ValueError: The hook has 3 words; it must have 5-12." }),
  ev(6, 'scout.angle_accepted', PICK_1 as unknown as Record<string, unknown>),
  ev(7, 'run.completed', { pick_count: 2 }),
];

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

type Handler = (url: string, init?: RequestInit) => Response | undefined;

function mockFetch(handler: Handler) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const res = handler(url, init);
    if (res) return res;
    throw new Error(`Unexpected request ${init?.method ?? 'GET'} ${url}`);
  });
  vi.stubGlobal('fetch', fn);
  return fn;
}

function renderPage(path = '/scout') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/scout" element={<ScoutPage />} />
        <Route path="/scout/:runId" element={<ScoutPage />} />
        <Route path="/runs/:runId" element={<div>run page</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

describe('Content Scout page', () => {
  beforeEach(() => setToken('test-frontend-token-1234567890'));
  afterEach(() => {
    clearToken();
    vi.unstubAllGlobals();
  });

  it('shows a finished run: picks with their real signals, readable activity, and every candidate', async () => {
    mockFetch((url) => {
      if (url.startsWith('/api/v1/scouts?')) return json({ items: [DONE], total: 1, page: 1, page_size: 30 });
      if (url === `/api/v1/scouts/${DONE.run_id}`) return json(DONE_DETAIL);
      if (url.startsWith(`/api/v1/runs/${DONE.run_id}/events`)) return json(DONE_EVENTS);
      return undefined;
    });
    renderPage();

    const picks = await screen.findByRole('region', { name: 'Proposed reels' });
    const first = within(picks).getByRole('article', { name: /P1: How to spot text written by AI/ });
    expect(within(first).getByText('Wikipedia reading +317% this week · 1,200 cited works')).toBeInTheDocument();
    expect(within(first).getByText('Research on “AI text detection”, e.g. Do teachers spot AI? (2024, cited 327)')).toBeInTheDocument();
    expect(within(first).getByRole('link', { name: 'source' })).toHaveAttribute('href', PICK_1.source_urls[0]);
    expect(within(picks).getByText('evidence: unknown')).toBeInTheDocument();

    const activity = screen.getByRole('region', { name: 'Scout activity' });
    expect(within(activity).getByText('Searching OpenAlex for “LLM sycophancy”')).toBeInTheDocument();
    expect(within(activity).getByText('Refused: The hook has 3 words; it must have 5-12.')).toBeInTheDocument();
    expect(within(activity).getByText('Finished with 2 pick(s)')).toBeInTheDocument();

    expect(screen.getByText('All candidates considered (2)')).toBeInTheDocument();
    expect(screen.getByText('a paper itself')).toBeInTheDocument();
    expect(screen.getByText('86 cited works')).toBeInTheDocument();
  });

  it('opens a new run with the pick filled in and starts nothing by itself', async () => {
    const fetchMock = mockFetch((url) => {
      if (url.startsWith('/api/v1/scouts?')) return json({ items: [DONE], total: 1, page: 1, page_size: 30 });
      if (url === `/api/v1/scouts/${DONE.run_id}`) return json(DONE_DETAIL);
      if (url.startsWith(`/api/v1/runs/${DONE.run_id}/events`)) return json(DONE_EVENTS);
      return undefined;
    });
    const user = userEvent.setup();
    renderPage();
    const card = await screen.findByRole('article', { name: /P2: Why AI chatbots flatter you/ });
    await user.click(within(card).getByRole('button', { name: 'Make this reel' }));

    const dialog = await screen.findByRole('dialog');
    expect((within(dialog).getByLabelText('Topic or research task') as HTMLTextAreaElement).value).toBe('Why AI chatbots flatter you');
    expect((within(dialog).getByLabelText('Content pillar') as HTMLSelectElement).value).toBe('ai_technology_future');
    const posts = fetchMock.mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === 'POST');
    expect(posts).toHaveLength(0);
  });

  it('starts a scout, then disables the button while one is running', async () => {
    const running: ScoutRunSummary = { ...DONE, run_id: '20261223-110000-scout', status: 'running', current_stage: 'searching',
      completed_at: null, duration_ms: null, pick_count: null, candidates_seen: null, decision_mode: null };
    let started = false;
    const fetchMock = mockFetch((url, init) => {
      if (url === '/api/v1/scouts' && init?.method === 'POST') {
        started = true;
        return json(running, 202);
      }
      if (url.startsWith('/api/v1/scouts?')) return json({ items: started ? [running, DONE] : [DONE], total: 1, page: 1, page_size: 30 });
      if (url === `/api/v1/scouts/${running.run_id}`) return json({ ...running, result: null });
      if (url === `/api/v1/scouts/${DONE.run_id}`) return json(DONE_DETAIL);
      if (url.startsWith(`/api/v1/runs/${running.run_id}/events`)) {
        return json([ev(1, 'run.started', {}, running.run_id),
          ev(2, 'scout.angle_accepted', PICK_1 as unknown as Record<string, unknown>, running.run_id)]);
      }
      if (url.startsWith(`/api/v1/runs/${DONE.run_id}/events`)) return json(DONE_EVENTS);
      if (url.includes('/stream')) return new Response('', { status: 503 });
      return undefined;
    });
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole('button', { name: 'Start scouting' }));
    expect(await screen.findByRole('button', { name: 'Scout running…' })).toBeDisabled();
    expect(fetchMock.mock.calls.some(([u, i]) => u === '/api/v1/scouts' && (i as RequestInit).method === 'POST')).toBe(true);
    // The live view shows the stage and an angle accepted before the run finished.
    expect(await screen.findByText('Searching research…')).toBeInTheDocument();
    expect(await screen.findByRole('article', { name: /P1: How to spot text written by AI/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeInTheDocument();
  });

  it('shows why a scout could not start', async () => {
    mockFetch((url, init) => {
      if (url === '/api/v1/scouts' && init?.method === 'POST') {
        return json({ error: { code: 'scout_running', message: 'A scout is already running: 20261223-110000-scout.' } }, 409);
      }
      if (url.startsWith('/api/v1/scouts?')) return json({ items: [], total: 0, page: 1, page_size: 30 });
      return undefined;
    });
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByText('No scout runs yet')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Start scouting' }));
    expect(await screen.findByText('A scout is already running: 20261223-110000-scout.')).toBeInTheDocument();
  });

  it('turns events into plain sentences', () => {
    const lines = scoutActivity([
      ev(1, 'tool.execution_started', { tool_name: 'check_evidence_depth', arguments: { research_query: 'chatbots flatter' } }),
      ev(2, 'tool.execution_failed', { tool_name: 'search_fresh_research', error: "Tool 'search_fresh_research' failed: HTTPStatusError: 503" }),
      ev(3, 'agent.final_rejected', { objection: 'Only 1 angle(s) accepted; aim for 3.' }),
      ev(4, 'agent.provider_failed', { category: 'location_unsupported', message: 'User location is not supported' }),
      ev(5, 'scout.angle_accepted', {}),
    ]);
    expect(lines.map((l) => [l.tone, l.text])).toEqual([
      ['info', 'Checking evidence for “chatbots flatter”'],
      ['danger', 'Failed: HTTPStatusError: 503'],
      ['warning', 'Not finished yet: Only 1 angle(s) accepted; aim for 3.'],
      ['danger', 'Model provider failed (location_unsupported): User location is not supported'],
    ]);
  });
});

describe('Scout picks in the New Run dialog', () => {
  beforeEach(() => setToken('test-frontend-token-1234567890'));
  afterEach(() => {
    clearToken();
    vi.unstubAllGlobals();
  });

  it('offers the latest finished picks and fills the topic only when one is chosen', async () => {
    const fetchMock = mockFetch((url) => {
      if (url.startsWith('/api/v1/scouts?')) {
        return json({ items: [{ ...DONE, run_id: 'x-running', status: 'running', pick_count: null }, DONE], total: 2, page: 1, page_size: 10 });
      }
      if (url === `/api/v1/scouts/${DONE.run_id}`) return json(DONE_DETAIL);
      return undefined;
    });
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <NewRunModal open onClose={() => undefined} />
      </MemoryRouter>,
    );
    const list = await screen.findByRole('list', { name: 'Scout proposals' });
    const topic = screen.getByLabelText('Topic or research task') as HTMLTextAreaElement;
    expect(topic.value).toBe('');
    await user.click(within(list).getByRole('button', { name: /Why AI chatbots flatter you/ }));
    expect(topic.value).toBe('Why AI chatbots flatter you');
    expect(fetchMock.mock.calls.every(([, init]) => (init as RequestInit | undefined)?.method !== 'POST')).toBe(true);
  });

  it('links to the Scout page when there are no picks yet', async () => {
    mockFetch((url) => (url.startsWith('/api/v1/scouts?') ? json({ items: [], total: 0, page: 1, page_size: 10 }) : undefined));
    const onClose = vi.fn();
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={['/runs']}>
        <Routes>
          <Route path="/runs" element={<NewRunModal open onClose={onClose} />} />
          <Route path="/scout" element={<div>scout page</div>} />
        </Routes>
      </MemoryRouter>,
    );
    expect(await screen.findByText('No Content Scout picks yet.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Scout topics' }));
    expect(onClose).toHaveBeenCalled();
    await waitFor(() => expect(screen.getByText('scout page')).toBeInTheDocument());
  });
});
