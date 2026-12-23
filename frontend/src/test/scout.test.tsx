import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { clearToken, setToken } from '../api/client';
import { NewRunModal } from '../components/NewRunModal';
import type { ScoutResult } from '../types';

const RESULT: ScoutResult = {
  picks: [
    {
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
    },
    {
      proposal_id: 'P2',
      angle: 'The hidden carbon cost of AI chips',
      hook: 'Every AI answer starts with a chip somewhere',
      reason: '',
      pillar: 'ai_technology_future',
      based_on: 'An Introduction to Life-Cycle Emissions of Artificial Intelligence Hardware',
      source_kind: 'scholarly_openalex',
      source_urls: ['https://doi.org/10.1109/example'],
      trend_signal: null,
      research_query: 'AI hardware emissions',
      evidence_depth: null,
      evidence_examples: [],
    },
  ],
  status: 'awaiting_human_choice',
  stop_reason: 'final_answer',
  iterations: 6,
  decision_mode: 'llm',
  candidates_seen: 9,
  notes: [],
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function renderModal() {
  return render(
    <MemoryRouter>
      <NewRunModal open onClose={() => undefined} />
    </MemoryRouter>,
  );
}

describe('ContentScout in the New Run dialog', () => {
  beforeEach(() => setToken('test-frontend-token-1234567890'));
  afterEach(() => {
    clearToken();
    vi.unstubAllGlobals();
  });

  it('shows the proposals with their real signals and fills the topic only when one is chosen', async () => {
    const fetchMock = vi.fn(async () => json(RESULT));
    vi.stubGlobal('fetch', fetchMock);
    const user = userEvent.setup();
    renderModal();

    await user.click(screen.getByRole('button', { name: 'Scout topics' }));
    const list = await screen.findByRole('list', { name: 'Scout proposals' });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/v1/topics/scout');
    expect(init.method).toBe('POST');

    expect(within(list).getByText('Wikipedia reading +317% this week · 1,200 cited works')).toBeInTheDocument();
    expect(within(list).getByText('evidence: unknown')).toBeInTheDocument();
    expect(
      within(list).getByText('Research on “AI text detection”, e.g. Do teachers spot AI? (2024, cited 327)'),
    ).toBeInTheDocument();
    expect(within(list).getAllByRole('link', { name: 'source' })[0]).toHaveAttribute(
      'href',
      'https://en.wikipedia.org/wiki/Signs_of_AI_writing',
    );

    const topic = screen.getByLabelText('Topic or research task') as HTMLTextAreaElement;
    expect(topic.value).toBe('');
    await user.click(within(list).getByRole('button', { name: /hidden carbon cost/ }));
    expect(topic.value).toBe('The hidden carbon cost of AI chips');
    expect((screen.getByLabelText('Content pillar') as HTMLSelectElement).value).toBe('ai_technology_future');
    expect(fetchMock).toHaveBeenCalledTimes(1); // Choosing never starts a run.
  });

  it('shows the error and the Scout notes', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({ detail: 'Content scout failed: ContentScout: provider down' }, 500)));
    const user = userEvent.setup();
    renderModal();
    await user.click(screen.getByRole('button', { name: 'Scout topics' }));
    expect(await screen.findByText(/provider down/)).toBeInTheDocument();

    vi.stubGlobal('fetch', vi.fn(async () => json({ ...RESULT, picks: [], notes: ['No angle passed the checks.'] })));
    await user.click(screen.getByRole('button', { name: 'Scout topics' }));
    await waitFor(() => expect(screen.getByText('No angle passed the checks.')).toBeInTheDocument());
  });
});
