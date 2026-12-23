import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';
import { clearToken, setToken } from '../api/client';
import { QuestionBoard, ResearchTimeline, StageStrip, deriveStages } from '../components/studio/Monitor';
import { ResearchGraph } from '../components/studio/ResearchGraph';
import { EvidenceExplorer, MetricCard } from '../components/studio/Sections';
import type { RunEvent } from '../types';
import type { InvestigationDetail, ResearchReport } from '../types/research';

const RUN = '20261220-100000-investigation-sleep';

function ev(seq: number, event_type: string, data: Record<string, any> = {}, severity: RunEvent['severity'] = 'info'): RunEvent {
  return {
    seq, event_id: `e${seq}`, run_id: RUN, agent_id: 'research_agent', event_type,
    timestamp: `2026-12-20T10:00:${String(seq).padStart(2, '0')}Z`, status: 'running', severity,
    correlation_id: null, provenance: 'live', data,
  };
}

const QUESTIONS = [
  { number: 1, text: 'Does sleep loss impair memory?', perspective: 'mechanism' },
  { number: 2, text: 'What do critics say?', perspective: 'critical' },
];

const detail: InvestigationDetail = {
  run_id: RUN, subject: 'Does sleep loss impair memory?', objectives: null, status: 'completed',
  research_state: 'partially_complete', created_at: '2026-12-20T10:00:00Z', completed_at: '2026-12-20T10:02:00Z',
  duration_ms: 120000, current_stage: 'completed', cancel_requested: false, error: null, source_count: 2,
  claim_count: 2, open_question_count: 1, confidence: null, parent_run_id: null, follow_up_kind: null,
  max_react_iterations: 8, stop_reason: 'final_answer_with_open_gaps',
  state_reasons: ['The agent finished although the criteria still failed.'],
  questions: [
    { number: 1, text: 'Does sleep loss impair memory?', perspective: 'mechanism', status: 'partially_answered', claim_labels: ['C1'], independent_sources: 1, searches_run: 2, reason: 'one source' },
    { number: 2, text: 'What do critics say?', perspective: 'critical', status: 'insufficient_evidence', claim_labels: [], independent_sources: 0, searches_run: 1, reason: 'searched, nothing' },
  ],
  sources: [
    {
      reference_id: 'arxiv:1', provider: 'arxiv', kind: 'preprint', title: 'Sleep and memory consolidation', url: 'https://example.org/1',
      authors: [], published: '2024-01-01', venue: null, doi: null, source_ids: {}, has_abstract: true, questions: [1],
      assessment: { relevance: 0.8, quality: 0.6, credibility: 0.5, methodology: 'not stated', evidence_strength: 0.5, recency: 1 },
      relevance_judged_by: 'model', read_status: 'extracted', independence_group: 1, limitations: [],
    },
  ],
  claims: [
    { label: 'C1', reference_id: 'arxiv:1', claim: 'Sleep deprivation reduced recall by 20%.', passage: 'Sleep deprivation reduced recall by 20%.', passage_location: 'abstract', passage_verbatim: true, kind: 'finding', answers: [0, 1], stance: null, verification: 'single_source_support' },
    { label: 'C2', reference_id: 'arxiv:1', claim: 'A fabricated-looking claim.', passage: 'not in the text', passage_location: 'abstract', passage_verbatim: false, kind: 'finding', answers: [], stance: null, verification: 'single_source_support' },
  ],
  relations: [], completion: null, searches: [], brief: null, trace: [], children: [], legacy_report: false,
  evidence_graph: {
    nodes: {
      'src:1': { id: 'src:1', node_type: 'source', text: 'Sleep and memory consolidation', source_url: 'https://example.org/1', metadata: {} },
      'claim:1': { id: 'claim:1', node_type: 'claim', text: 'Sleep deprivation reduced recall by 20%.', source_url: null, metadata: { answers: [0, 1], evidence: 'Sleep deprivation reduced recall by 20%.' } },
    },
    edges: [{ source_id: 'src:1', target_id: 'claim:1', relation: 'reports', score: 1, evidence: '' }],
  },
};

describe('Research Studio monitor', () => {
  it('derives stage states only from events that happened', () => {
    const stages = deriveStages([ev(1, 'run.started'), ev(2, 'research.questions_set', { questions: QUESTIONS })]);
    const by = Object.fromEntries(stages.map((s) => [s.key, s.state]));
    expect(by.planning).toBe('done');
    expect(by.discovery).toBe('not_started');
    expect(by.completion).toBe('not_started');
    expect(by.audit).toBe('not_started');
  });

  it('marks the active stage as failed when the run fails', () => {
    const stages = deriveStages([ev(1, 'run.started'), ev(2, 'run.failed', { error: 'quota' })]);
    expect(stages.find((s) => s.key === 'planning')?.state).toBe('failed');
  });

  it('shows the quality audit only once it ran, and a failed audit as failed', () => {
    const before = deriveStages([ev(1, 'run.started')]).find((s) => s.key === 'audit');
    expect(before?.state).toBe('not_started');
    const after = deriveStages([ev(1, 'run.started'), ev(2, 'research.audit_completed', { audit_status: 'failed', blocking_issues: ['x'] })]);
    expect(after.find((s) => s.key === 'audit')?.state).toBe('failed');
    render(<StageStrip events={[ev(1, 'run.started')]} />);
    expect(screen.getByText('Quality audit')).toBeInTheDocument();
  });

  it('shows pipeline progress counted only from finished stages', () => {
    render(<StageStrip events={[ev(1, 'run.started'), ev(2, 'research.questions_set', { questions: QUESTIONS })]} />);
    expect(screen.getByText('1/7 stages')).toBeInTheDocument();
  });

  it('tags question rows with their status so they can be colour-coded', () => {
    const { container } = render(<QuestionBoard events={[]} final={detail.questions} onSelect={() => undefined} />);
    const statuses = [...container.querySelectorAll('.question-item')].map((el) => el.getAttribute('data-status'));
    expect(statuses).toEqual(['partially_answered', 'insufficient_evidence']);
  });

  it('labels live question status as provisional', () => {
    render(<QuestionBoard events={[ev(1, 'research.questions_set', { questions: QUESTIONS }), ev(2, 'research.status', { answered_by: { 1: ['C1'] } })]} />);
    expect(screen.getByText('1 claim(s) so far')).toBeInTheDocument();
    expect(screen.getByText('Unanswered so far')).toBeInTheDocument();
    expect(screen.getByText(/Live status is provisional/)).toBeInTheDocument();
  });

  it('shows the timeline with search results, rejections and the agent\'s stated reason', () => {
    render(
      <ResearchTimeline
        events={[
          ev(1, 'discovery.searches_completed', { round: 1, screened_by: 'model', pool_size: 7, results: [{ source: 'openalex', status: 'ok', new_items: 5, duplicates: 1, off_topic: 0, latency_ms: 840, cached: false }] }),
          ev(2, 'agent.decision_recorded', { action: 'discover', decision_summary: 'Need critical evidence for Q2', status: 'continue' }),
          ev(3, 'agent.final_rejected', { rejection: 1, objection: 'Q2 has no answer' }, 'warning'),
          ev(4, 'tool.execution_started', { tool_name: 'discover' }),
        ]}
      />,
    );
    expect(screen.getByText('Search results · round 1')).toBeInTheDocument();
    expect(screen.getByText(/openalex: ok · 5 new/)).toBeInTheDocument();
    expect(screen.getByText('Stated reason: Need critical evidence for Q2')).toBeInTheDocument();
    expect(screen.getByText('Finish rejected (1/2)')).toBeInTheDocument();
    expect(screen.queryByText(/tool.execution_started/)).not.toBeInTheDocument();
  });
});

describe('Research Studio evidence and metrics', () => {
  it('never shows a non-verbatim passage as evidence', async () => {
    const user = userEvent.setup();
    render(<MemoryRouter><EvidenceExplorer detail={detail} /></MemoryRouter>);
    await user.click(screen.getByRole('tab', { name: /Claims/ }));
    await user.click(screen.getByRole('button', { name: /A fabricated-looking claim/ }));
    expect(screen.getByText(/not found word for word/)).toBeInTheDocument();
    expect(screen.queryByText('not in the text')).not.toBeInTheDocument();
  });

  it('shows missing source fields as not stated, not as blanks', async () => {
    const user = userEvent.setup();
    render(<MemoryRouter><EvidenceExplorer detail={detail} /></MemoryRouter>);
    await user.click(screen.getByRole('button', { name: /Sleep and memory consolidation/ }));
    expect(screen.getAllByText('Not stated by the source').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('Not recognised in the abstract')).toBeInTheDocument();
  });

  it('renders an unmeasured metric as Not evaluated', () => {
    render(<MetricCard m={{ key: 'confidence_calibration', label: 'Confidence calibration', group: 'research_quality', state: 'not_evaluated', value: null, display: 'Not evaluated', higher_is_better: null, detail: 'No calibration data.' }} />);
    expect(screen.getByText('Not evaluated')).toBeInTheDocument();
    expect(screen.queryByText('0')).not.toBeInTheDocument();
  });

  it('draws question nodes linked through recorded answers and marks unanswered ones', async () => {
    const user = userEvent.setup();
    render(<ResearchGraph detail={detail} />);
    expect(screen.getByRole('button', { name: /Question Q2: What do critics say/ })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Claim claim:1/ }));
    const panel = screen.getByText(/Relationships \(3\)/).parentElement as HTMLElement;
    expect(within(panel).getAllByText('Answers')).toHaveLength(2);
  });
});

describe('Research Studio pages', () => {
  const report: ResearchReport = {
    run_id: RUN, research_question: detail.subject, objectives: null,
    final_status: { research_state: 'partially_complete', run_status: 'completed', reasons: ['The agent finished although the criteria still failed.'], stop_reason: 'final_answer_with_open_gaps' },
    executive_summary: { text: 'Abstract text.', provenance: "Abstract of the primary source, not the agent's words.", source_url: null },
    main_findings: [], other_findings: [], supporting_evidence: [], contradictory_evidence: [], limitations: [],
    unanswered_questions: [detail.questions[1]], questions: detail.questions,
    confidence: { value: null, reasons: [], state: 'not_evaluated' },
    agent_interpretations: { note: 'Model wording, not evidence.', title: null, suggested_hook: null, content_angles: [], audience_relevance: null },
    unverified_hypotheses: { items: [], note: 'None recorded.' }, bibliography: [], legacy_report: false,
  };
  let posted: Array<{ url: string; body: unknown }> = [];

  beforeEach(() => {
    setToken('test-frontend-token-1234567890');
    posted = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const json = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status, headers: { 'Content-Type': 'application/json' } });
      if (init?.method === 'POST') {
        posted.push({ url, body: init.body ? JSON.parse(String(init.body)) : null });
        if (url.endsWith('/api/v1/investigations')) return json({ ...detail, status: 'queued', research_state: null }, 202);
        return json({});
      }
      if (url.includes('/report')) return json(report);
      if (url.includes('/stream')) return new Response('', { status: 503 });
      if (url.includes('/events')) return json({ items: [ev(1, 'run.completed')], next_after_seq: 1 });
      if (url.match(/\/api\/v1\/investigations\/[^?]+$/)) return json(detail);
      if (url.includes('/api/v1/investigations')) return json({ items: [detail], page: 1, page_size: 20, total: 1 });
      return json({});
    }));
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    clearToken();
  });

  it('validates the subject and starts an investigation once', async () => {
    const user = userEvent.setup();
    render(<MemoryRouter initialEntries={['/research-studio']}><AppRoutes /></MemoryRouter>);
    const start = await screen.findByRole('button', { name: 'Start Investigation' });
    expect(start).toBeDisabled();
    await user.type(screen.getByLabelText('Research subject'), 'Does sleep loss impair memory?');
    await user.click(start);
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0].body).toMatchObject({ subject: 'Does sleep loss impair memory?', max_react_iterations: 8 });
  });

  it('fills the subject from an example chip and adjusts the budget', async () => {
    const user = userEvent.setup();
    render(<MemoryRouter initialEntries={['/research-studio']}><AppRoutes /></MemoryRouter>);
    const chip = await screen.findByRole('button', { name: /microplastics in drinking water/ });
    await user.click(chip);
    expect(screen.getByLabelText('Research subject')).toHaveValue('Do microplastics in drinking water harm human health?');
    expect(screen.getByRole('button', { name: 'Start Investigation' })).toBeEnabled();
    expect(screen.getByText('No investigation selected')).toBeInTheDocument();
  });

  it('offers to resume an investigation that a provider outage paused', async () => {
    const paused = { ...detail, research_state: 'pending_evaluation', state_reasons: ['The model provider failed during the investigation.'] };
    const base = globalThis.fetch as unknown as (i: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (!init?.method && url.match(/\/api\/v1\/investigations\/[^/?]+$/)) {
        return new Response(JSON.stringify(paused), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return base(input, init);
    }));
    const user = userEvent.setup();
    render(<MemoryRouter initialEntries={[`/investigations/${RUN}`]}><AppRoutes /></MemoryRouter>);
    expect(await screen.findByText(/Paused, not judged/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Resume investigation' }));
    await waitFor(() => expect(posted.some((p) => p.url.endsWith(`/investigations/${RUN}/resume`))).toBe(true));
  });

  it('lists investigations with their research state', async () => {
    render(<MemoryRouter initialEntries={['/investigations']}><AppRoutes /></MemoryRouter>);
    expect(await screen.findByRole('link', { name: detail.subject })).toBeInTheDocument();
    expect(screen.getByText('Partially Complete')).toBeInTheDocument();
  });

  it('marks an incomplete report as incomplete research', async () => {
    render(<MemoryRouter initialEntries={[`/investigations/${RUN}?tab=report`]}><AppRoutes /></MemoryRouter>);
    expect(await screen.findByText(/This report is incomplete research/)).toBeInTheDocument();
    expect(screen.getByText('11. Unanswered questions')).toBeInTheDocument();
    expect(screen.getByText('14. Audit results')).toBeInTheDocument();
    expect(screen.getByText(/Not audited/)).toBeInTheDocument();
    expect(screen.getAllByText('Not evaluated').length).toBeGreaterThan(0);
  });
});
